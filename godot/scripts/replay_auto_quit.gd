extends Node
class_name ReplayAutoQuit
## Stops the scene when a PoseSplineFollower reaches the end of its keypoints file,
## so every replay has the same length. Loggers flush and close their files on exit.

@export var follower: PoseSplineFollower
## Extra seconds to keep running after the last keypoint
@export var extra_time: float = 0.0


func _physics_process(_delta: float) -> void:
	if follower == null or follower.spline.times.is_empty():
		return
	if follower.t_elapsed > follower.spline.times[-1] + extra_time:
		print("ReplayAutoQuit: trajectory finished at t = %.2f s, quitting" % follower.t_elapsed)
		set_physics_process(false)
		get_tree().quit()
