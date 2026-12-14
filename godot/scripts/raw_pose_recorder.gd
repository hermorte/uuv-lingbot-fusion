extends Node
class_name RawPoseRecorder
## Logs the raw Godot world pose (global_transform) of a node, for replay with
## PoseSplineFollower. No NED or other frame conversion, so the replay is exact.
## Time starts when SimulationClock starts running, like PoseSplineFollower.

@export var target: Node3D                       ## the node to record, e.g. CameraSensor
@export var out_path: String = "user://SimulationOutput/raw_pose.csv"

var _f: FileAccess
var _t := 0.0
var _rows := 0


func _ready() -> void:
	DirAccess.make_dir_recursive_absolute(out_path.get_base_dir())
	_f = FileAccess.open(out_path, FileAccess.WRITE)
	if _f == null:
		push_error("RawPoseRecorder: cannot open " + out_path)
		set_physics_process(false)
		return
	_f.store_csv_line(PackedStringArray(["t", "px", "py", "pz",
		"bxx", "bxy", "bxz", "byx", "byy", "byz", "bzx", "bzy", "bzz"]))
	print("RawPoseRecorder: writing ", ProjectSettings.globalize_path(out_path))


func _physics_process(delta: float) -> void:
	if not SimulationClock.running:
		return
	var xf := target.global_transform
	var b := xf.basis
	var v := [_t, xf.origin.x, xf.origin.y, xf.origin.z,
		b.x.x, b.x.y, b.x.z, b.y.x, b.y.y, b.y.z, b.z.x, b.z.y, b.z.z]
	_f.store_csv_line(PackedStringArray(v.map(func(x): return "%.9f" % x)))
	_t += delta
	_rows += 1
	if _rows % 50 == 0:
		_f.flush()


func _exit_tree() -> void:
	if _f:
		_f.flush()
		_f.close()
