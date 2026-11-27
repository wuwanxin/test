extends Node
## All animation keys are imported Fox keys. Only sampling time is set here.
var subjects := ["control_cat", "our_biped_dog"]
var cells: Array = []
var cameras: Array = []
var players: Array = []
var skeletons: Array = []
var centers: Array = []
var sizes: Array = []
var out := ""
var report := {"passed":false,"generation_rerun":false,"fur":false,"manual_animation":false,"snapshots":[],"subjects":[]}

func _ready() -> void:
	get_tree().auto_accept_quit = false
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--capture="):out = arg.trim_prefix("--capture=")
	assert(not out.is_empty())
	DirAccess.make_dir_recursive_absolute(out)
	var overlay := CanvasLayer.new()
	add_child(overlay)
	for row in subjects.size():
		for col in 3:
			var viewport := SubViewport.new()
			viewport.size = Vector2i(512,512)
			viewport.own_world_3d = true
			viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
			viewport.msaa_3d = Viewport.MSAA_2X
			add_child(viewport)
			var rect := TextureRect.new()
			rect.position = Vector2(col*512,row*512)
			rect.size = Vector2(512,512)
			rect.texture = viewport.get_texture()
			overlay.add_child(rect)
			var stage := Node3D.new()
			viewport.add_child(stage)
			var env_node := WorldEnvironment.new()
			var env := Environment.new()
			env.background_mode = Environment.BG_COLOR
			env.background_color = Color(0.68,0.71,0.75)
			env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
			env.ambient_light_color = Color.WHITE
			env.ambient_light_energy = 0.65
			env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
			env_node.environment = env
			stage.add_child(env_node)
			var light := DirectionalLight3D.new()
			light.rotation_degrees = Vector3(-48,-35,0)
			light.light_energy = 1.0
			light.shadow_enabled = true
			stage.add_child(light)
			var filename: String = ["unbound.glb","character_static.glb","character.glb"][col]
			var model := (load("res://assets/%s/%s" % [subjects[row],filename]) as PackedScene).instantiate()
			stage.add_child(model)
			if col == 0:
				var meshes := model.find_children("*","MeshInstance3D",true,false)
				assert(meshes.size() == 1)
				var bounds: AABB = meshes[0].global_transform * meshes[0].get_aabb()
				centers.append(bounds.get_center()-Vector3(0,bounds.position.y,0))
				sizes.append(maxf(bounds.size.x,maxf(bounds.size.y,bounds.size.z)))
				model.position.y -= bounds.position.y
			else:
				var raw_mesh: MeshInstance3D = model.find_children("*","MeshInstance3D",true,false)[0]
				var rest_bounds: AABB = raw_mesh.global_transform * raw_mesh.get_aabb()
				model.position.y -= rest_bounds.position.y
			var camera := Camera3D.new()
			stage.add_child(camera)
			camera.projection = Camera3D.PROJECTION_ORTHOGONAL
			camera.size = sizes[row]*1.5
			camera.current = true
			cameras.append(camera)
			cells.append(viewport)
			var ground := MeshInstance3D.new()
			var plane := PlaneMesh.new()
			plane.size = Vector2(200,200)
			ground.mesh = plane
			ground.position.y = -0.003
			var material := StandardMaterial3D.new()
			material.albedo_color = Color(0.70,0.73,0.77)
			material.roughness = 0.9
			ground.material_override = material
			stage.add_child(ground)
			for skel: Skeleton3D in model.find_children("*","Skeleton3D",true,false):
				skel.reset_bone_poses()
				skel.force_update_all_bone_transforms()
			if col == 2:
				var player: AnimationPlayer = model.find_children("*","AnimationPlayer",true,false)[0]
				player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
				player.stop()
				players.append(player)
				var skel: Skeleton3D = model.find_children("*","Skeleton3D",true,false)[0]
				skeletons.append(skel)
				var bones := []
				for i in skel.get_bone_count():bones.append(skel.get_bone_name(i))
				report.subjects.append({"id":subjects[row],"bones":bones,"clips":player.get_animation_list()})
	call_deferred("_capture")

func _view(direction: Vector3) -> void:
	for i in cameras.size():
		var row := i/3
		cameras[i].look_at_from_position(centers[row]+direction*sizes[row],centers[row])

func _settle() -> void:
	await get_tree().process_frame
	await get_tree().process_frame
	await RenderingServer.frame_post_draw

func _save(index: int, name: String) -> void:
	var error: Error = cells[index].get_texture().get_image().save_png(out.path_join(name+".png"))
	assert(error == OK)

func _capture() -> void:
	var views := {"threequarter":Vector3(1.5,0.8,2),"front":Vector3(2,0.15,0),"side":Vector3(0,0.15,2)}
	for name in views:
		_view(views[name])
		await _settle()
		for row in subjects.size():
			for col in 3:_save(row*3+col,"%s_%s_rest_%d" % [subjects[row],name,col])
	_view(views.threequarter)
	for clip in ["Survey","Walk","Run"]:
		for player: AnimationPlayer in players:
			var selected := ""
			for name in player.get_animation_list():
				if name == clip or name.ends_with("/"+clip):selected = name
			assert(not selected.is_empty())
			player.get_animation(selected).loop_mode = Animation.LOOP_LINEAR
			player.play(selected)
		for frame in 45:
			var time := float(frame)/15.0
			for player: AnimationPlayer in players:
				player.seek(fmod(time,player.current_animation_length),true)
				player.advance(0)
			await _settle()
			var snapshot := {"clip":clip,"frame":frame,"sample_time":time,"poses":[]}
			for row in subjects.size():
				_save(row*3+2,"%s_%s_%03d" % [subjects[row],clip,frame])
				var poses := []
				for i in skeletons[row].get_bone_count():poses.append(str(skeletons[row].get_bone_pose(i)))
				snapshot.poses.append(poses)
			report.snapshots.append(snapshot)
		print("CAPTURED ",clip)
	report.passed = true
	report["gpu"] = RenderingServer.get_rendering_device().get_device_name()
	var stream := FileAccess.open(out.path_join("runtime.json"),FileAccess.WRITE)
	stream.store_string(JSON.stringify(report,"\t"))
	stream.close()
	print("CONTROL_COMPLETED")
	get_tree().quit()
