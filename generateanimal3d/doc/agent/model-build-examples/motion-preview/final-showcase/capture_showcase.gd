extends SceneTree

const GROUPS := ["body_fur", "ear_fur", "face_fur", "leg_fur", "mouse_fur", "neck", "tail_fur"]


func _initialize() -> void:
	run.call_deferred()


func run() -> void:
	var args := OS.get_cmdline_user_args()
	assert(args.size() == 2)
	assert(RenderingServer.get_rendering_device() != null)
	var animal := args[0]
	var destination := args[1]
	var asset := "res://assets/" + animal
	var motion: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(asset + "/motion.json"))
	var world := Node3D.new()
	root.add_child(world)
	root.msaa_3d = Viewport.MSAA_2X

	var backdrop := WorldEnvironment.new()
	backdrop.environment = Environment.new()
	backdrop.environment.background_mode = Environment.BG_COLOR
	backdrop.environment.background_color = Color("#e7edf3")
	backdrop.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	backdrop.environment.ambient_light_color = Color.WHITE
	backdrop.environment.ambient_light_energy = 0.65
	world.add_child(backdrop)
	var key := DirectionalLight3D.new()
	key.rotation_degrees = Vector3(-50, -29, 0)
	key.light_energy = 1.05
	key.shadow_enabled = true
	world.add_child(key)
	var rim := DirectionalLight3D.new()
	rim.rotation_degrees = Vector3(-36, 150, 0)
	rim.light_energy = 0.45
	world.add_child(rim)
	var floor := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(100.0, 100.0)
	floor.mesh = plane
	floor.position.y = float(motion.floor_y) - 0.002
	var ground := StandardMaterial3D.new()
	ground.albedo_color = Color("#e4e8ee")
	ground.roughness = 0.95
	floor.material_override = ground
	world.add_child(floor)
	var camera := Camera3D.new()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 0.70 if animal == "cat" else 0.73
	world.add_child(camera)
	camera.current = true

	var state := GLTFState.new()
	var reader := GLTFDocument.new()
	assert(reader.append_from_file(asset + "/character.glb", state) == OK)
	var model := reader.generate_scene(state, 25, false)
	world.add_child(model)
	var skeleton: Skeleton3D = model.find_children("*", "Skeleton3D", true, false)[0]
	assert(skeleton.get_bone_count() == 35)
	var fur: Array[TressFXHair] = []
	var shade := ShaderMaterial.new()
	shade.shader = load("res://addons/tressfx/shaders/tressfx_strand.gdshader")
	shade.set_shader_parameter("base_albedo", load(asset + "/albedo.png"))
	shade.set_shader_parameter("fiber_radius", 0.0001)
	shade.set_shader_parameter("fiber_ratio", 0.16)
	shade.set_shader_parameter("k_diffuse", 0.22)
	shade.set_shader_parameter("k_spec1", 0.002)
	shade.set_shader_parameter("k_spec2", 0.025)
	shade.set_shader_parameter("root_shadow", 0.25)
	for group in GROUPS:
		var hair := TressFXHair.new()
		hair.name = group
		hair.tfx_path = "%s/%s.tfx" % [asset, group]
		hair.tfxbone_path = "%s/%s.tfxbone" % [asset, group]
		hair.hair_skeleton = skeleton
		hair.num_follow_hairs = 0
		hair.gravity = 0.0
		hair.wind_magnitude = 0.0
		hair.damping = 0.25
		hair.global_range = 1.0
		hair.global_stiffness = 0.88
		hair.vsp_coeff = 0.0
		hair.material = shade.duplicate()
		world.add_child(hair)
		fur.append(hair)

	var player: AnimationPlayer = model.find_children("*", "AnimationPlayer", true, false)[0]
	var clip := ""
	for name in player.get_animation_list():
		if name != "RESET":
			clip = name
	assert(not clip.is_empty())
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	player.play(clip)
	player.advance(0.0)
	assert(DirAccess.make_dir_recursive_absolute(destination) == OK)
	var tracking_center := Vector3(-0.11 if animal == "cat" else -0.10, 0.015, 0)
	var view_offset := Vector3(0.60, 0.40, 2.05)
	var first_x := float(motion.root_x[0])
	camera.look_at_from_position(tracking_center + view_offset, tracking_center)
	for i in range(12):
		await RenderingServer.frame_post_draw
	var sampled_poses := []
	var knee := skeleton.find_bone("SMAL_18")
	assert(knee >= 0)
	for i in range(motion.times.size()):
		player.seek(float(motion.times[i]), true)
		var center := tracking_center + Vector3(float(motion.root_x[i]) - first_x, 0, 0)
		camera.look_at_from_position(center + view_offset, center)
		await RenderingServer.frame_post_draw
		await RenderingServer.frame_post_draw
		assert(root.get_texture().get_image().save_png(destination.path_join("frame-%03d.png" % i)) == OK)
		sampled_poses.append(str(skeleton.get_bone_pose_rotation(knee)))
	var counts := {}
	for hair in fur:
		assert(hair.get_guide_strand_count() > 0 and hair.get_vertices_per_strand() == 32)
		counts[hair.name] = hair.get_guide_strand_count()
	assert(sampled_poses[0] != sampled_poses[motion.times.size() / 2])
	var report := FileAccess.open(destination.path_join("render-report.json"), FileAccess.WRITE)
	report.store_string(JSON.stringify({"animal": animal, "clip": clip, "frames": sampled_poses.size(),
		"guide_groups": counts, "gpu": RenderingServer.get_rendering_device().get_device_name()}, "\t"))
	report.close()
	print("FINAL_CAPTURE_COMPLETE ", animal, " ", sampled_poses.size())
	quit()
