extends Node3D
## Existing AnimationPlayer tracks only. No hand-authored motion curves.
var actors: Array = []
var hair_nodes: Array = []
var skeletons: Array = []
var players: Array = []
var rig_lines: Array = []
var capture_out := ""
var frame := 0
var label: Label
var snapshots: Array = []
var active_clip := ""
var preview_clips: Array = []
var mode := "pair"
var subject_ids: Array = []
var capture := false
var stats: Dictionary = {"passed":false,"source_motion":[],"manual_motion":false,"subjects":[],"captures":[]}

func _ready() -> void:
	subject_ids = JSON.parse_string(FileAccess.get_file_as_string("res://subjects.json"))
	var manifest: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://render_manifest.json"))
	preview_clips = manifest.clips
	assert(preview_clips.size() == 3)
	stats.source_motion = manifest.source_motion
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--capture="):
			capture_out = arg.trim_prefix("--capture=")
			capture = true
	if capture:
		DirAccess.make_dir_recursive_absolute(capture_out)
		get_tree().auto_accept_quit = false
	var environment := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.60,0.64,0.69)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color.WHITE
	env.ambient_light_energy = 0.4
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	environment.environment = env
	add_child(environment)
	var light := DirectionalLight3D.new()
	light.rotation_degrees = Vector3(-48,-35,0)
	light.light_energy = 1.1
	light.shadow_enabled = true
	add_child(light)
	var right := Vector3(2,0,-1.4).normalized()
	if mode == "reference":
		_add_actor("Fox",Vector3.ZERO,true)
	else:
		for i in subject_ids.size():
			_add_actor(str(subject_ids[i]),right*(float(i)-float(subject_ids.size()-1)/2.0)*1.28,false)
	var camera := Camera3D.new()
	add_child(camera)
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 1.45 if mode == "pair" else 1.25
	camera.look_at_from_position(Vector3(1.6,1.3,2.3),Vector3(-0.08,0.27,0))
	camera.current = true
	var plane := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(200,200)
	plane.mesh = pm
	var material := StandardMaterial3D.new()
	material.albedo_color = Color(0.72,0.76,0.8)
	material.roughness = 0.9
	plane.material_override = material
	plane.position.y = 0
	add_child(plane)
	var layer := CanvasLayer.new();add_child(layer)
	label = Label.new();layer.add_child(label)
	label.position = Vector2(20,15)
	label.add_theme_color_override("font_color",Color(0.1,0.16,0.22))
	label.add_theme_font_size_override("font_size",21)
	label.text = " / ".join(subject_ids)+" | "+" / ".join(preview_clips)+" | selected donor presets"
	if capture:
		for h in hair_nodes:h.visible = false
	else:_play(str(preview_clips[1]))
	RenderingServer.frame_post_draw.connect(_after_draw)

func _add_actor(animal: String, offset: Vector3, reference: bool) -> void:
	var actor := Node3D.new();actor.name = animal+"_actor";actor.position = offset;add_child(actor)
	var path := "res://assets/Fox.glb" if reference else "res://assets/%s/character.glb" % animal
	var model := (load(path) as PackedScene).instantiate()
	actor.add_child(model)
	if reference:
		model.scale = Vector3.ONE*0.01
		model.rotation.y = PI/2
	var lowest := INF
	for mesh in model.find_children("*","MeshInstance3D",true,false):
		var bounds: AABB = mesh.global_transform * mesh.get_aabb()
		lowest = minf(lowest,bounds.position.y)
	assert(lowest < INF)
	actor.position.y -= lowest
	var found := model.find_children("*","Skeleton3D",true,false)
	assert(found.size() == 1)
	var skel: Skeleton3D = found[0]
	var animation_player: AnimationPlayer = model.find_children("*","AnimationPlayer",true,false)[0]
	actors.append(actor);skeletons.append(skel);players.append(animation_player)
	var bone_names := []
	for i in skel.get_bone_count():bone_names.append(skel.get_bone_name(i))
	stats.subjects.append({"animal":animal,"bones":bone_names,"animations":animation_player.get_animation_list()})
	print("SUBJECT_READY ",animal," bones=",bone_names.size()," animations=",animation_player.get_animation_list())
	if not reference:
		for group in ["body_fur","ear_fur","face_fur","leg_fur","mouse_fur","neck","tail_fur"]:
			var hair := TressFXHair.new()
			hair.name = group
			hair.tfx_path = "res://assets/%s/%s.tfx" % [animal,group]
			hair.tfxbone_path = "res://assets/%s/%s.tfxbone" % [animal,group]
			hair.hair_skeleton = skel
			hair.num_follow_hairs = 0
			hair.gravity = 0.0
			hair.wind_magnitude = 0.0
			var mat := ShaderMaterial.new()
			mat.shader = load("res://addons/tressfx/shaders/tressfx_strand.gdshader")
			mat.set_shader_parameter("base_albedo",load("res://assets/%s/albedo.png" % animal))
			mat.set_shader_parameter("fiber_radius",0.0001)
			mat.set_shader_parameter("fiber_ratio",0.16)
			mat.set_shader_parameter("k_diffuse",0.22)
			mat.set_shader_parameter("k_spec1",0.002)
			mat.set_shader_parameter("k_spec2",0.025)
			mat.set_shader_parameter("root_shadow",0.25)
			hair.material = mat
			actor.add_child(hair);hair_nodes.append(hair)

func _play(clip: String) -> void:
	active_clip = clip
	for player: AnimationPlayer in players:
		var selected := ""
		for name in player.get_animation_list():
			if name == clip or name.ends_with("/"+clip):selected = name
		assert(not selected.is_empty())
		player.stop()
		player.get_animation(selected).loop_mode = Animation.LOOP_LINEAR
		player.play(selected)
		player.seek(0.0,true)
	if label:label.text = (" / ".join(subject_ids) if mode == "pair" else "ORIGINAL FOX PRESET")+" | "+clip+" | skeleton animation + skinned hair"

func _rig_overlay() -> void:
	var material := StandardMaterial3D.new()
	material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	material.albedo_color = Color(0.0,0.6,0.8)
	material.no_depth_test = true
	for skel: Skeleton3D in skeletons:
		var lines := ImmediateMesh.new()
		lines.surface_begin(Mesh.PRIMITIVE_LINES,material)
		for i in skel.get_bone_count():
			var parent := skel.get_bone_parent(i)
			if parent >= 0:
				lines.surface_add_vertex(skel.global_transform*skel.get_bone_global_pose(parent).origin)
				lines.surface_add_vertex(skel.global_transform*skel.get_bone_global_pose(i).origin)
		lines.surface_end()
		var instance := MeshInstance3D.new();instance.mesh = lines;add_child(instance);rig_lines.append(instance)

func _shot(name: String) -> void:
	get_viewport().get_texture().get_image().save_png(capture_out.path_join(name+".png"))

func _snapshot() -> void:
	var all_poses := []
	for skel: Skeleton3D in skeletons:
		var poses := []
		for i in skel.get_bone_count():poses.append({"name":skel.get_bone_name(i),"pose":str(skel.get_bone_pose(i))})
		all_poses.append(poses)
	snapshots.append({"frame":frame,"clip":active_clip,"times":players.map(func(p):return p.current_animation_position),"poses":all_poses})

func _after_draw() -> void:
	if not capture:return
	frame += 1
	if frame%60 == 0:print("CAPTURE_PROGRESS ",frame)
	if frame == 30:_shot("01_body_rest");_rig_overlay()
	if frame == 40:_shot("02_rig_rest")
	if frame == 41:
		for n in rig_lines:n.queue_free()
		for h in hair_nodes:h.visible = true
	if frame == 60:_shot("03_fur_rest");_play(str(preview_clips[0]))
	if frame >= 62 and frame < 164 and frame%2 == 0:
		_shot("%s_%03d" % [preview_clips[0],(frame-62)/2]);_snapshot()
	if frame == 164:_play(str(preview_clips[1]))
	if frame >= 166 and frame < 256 and frame%2 == 0:
		_shot("%s_%03d" % [preview_clips[1],(frame-166)/2]);_snapshot()
	if frame == 256:_play(str(preview_clips[2]))
	if frame >= 258 and frame < 348 and frame%2 == 0:
		_shot("%s_%03d" % [preview_clips[2],(frame-258)/2]);_snapshot()
	if frame == 348:
		stats["passed"] = true;stats["snapshots"] = snapshots
		stats["gpu"] = RenderingServer.get_rendering_device().get_device_name()
		stats["hair_nodes"] = hair_nodes.size();stats["physics_wind_and_collision_tested"] = false
		var file := FileAccess.open(capture_out.path_join("validation.json"),FileAccess.WRITE)
		file.store_string(JSON.stringify(stats,"\t"));file.close()
		print("CAPTURE_COMPLETED ",mode)
		get_tree().quit()

func _unhandled_key_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed:
		if event.keycode == KEY_1:_play(str(preview_clips[0]))
		if event.keycode == KEY_2:_play(str(preview_clips[1]))
		if event.keycode == KEY_3:_play(str(preview_clips[2]))
		if event.keycode == KEY_H:
			for hair in hair_nodes:hair.visible = not hair.visible
