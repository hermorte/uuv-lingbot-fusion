extends Node
class_name RunFolder
## Gives every run its own output folder:
##   user://SimulationOutput/<Scene>/<run>/<run>_csv/    (all TableLoggers, e.g. GroundTruthToCSV)
##   user://SimulationOutput/<Scene>/<run>/<run>_pics/   (all other SensorLoggers, e.g. CameraImageLogger)
##   user://SimulationOutput/<Scene>/<run>/<run>_raw_pose.csv   (RawPoseRecorder, if present)
##
## Place this node as the FIRST child of the scene root. It sets the loggers'
## `subdirectory` in _enter_tree(), before the loggers create their files in _ready().

## Name of the run folder. Empty = "run_<date>T<time>".
@export var run_name: String = ""
## Added after the timestamp when run_name is empty, e.g. "fov60" -> run_2026-11-04T16-05-00_fov60
@export var tag: String = ""


func _enter_tree() -> void:
	var stamp := Time.get_datetime_string_from_system().replace(":", "-")
	var run := run_name
	if run.is_empty():
		run = "run_%s" % stamp
		if not tag.is_empty():
			run += "_%s" % tag

	var root: Node = owner if owner != null else get_parent()
	var n_csv := 0
	var n_pics := 0
	for n in root.find_children("*", "", true, false):
		if n is TableLogger:
			n.subdirectory = "%s/%s_csv" % [run, run]
			n_csv += 1
		elif n is SensorLogger:
			n.subdirectory = "%s/%s_pics" % [run, run]
			n_pics += 1
		elif n.get_script() != null and n.has_method("_physics_process") and "out_path" in n:
			# RawPoseRecorder (or similar): one CSV next to the two folders
			n.out_path = "user://SimulationOutput/%s/%s/%s_raw_pose.csv" % [root.name, run, run]

	print("RunFolder: user://SimulationOutput/%s/%s  (%d csv logger(s), %d image logger(s))"
		% [root.name, run, n_csv, n_pics])
