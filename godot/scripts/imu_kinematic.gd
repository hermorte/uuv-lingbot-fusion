extends IMUSensor
class_name IMUKinematic

## IMU that derives its motion from its own global transform (finite differences per physics step)
## instead of a parent RigidBody3D. Use it on kinematically moved nodes, e.g. under PoseSplineFollower.
## Noise and bias settings and the output (signal "sample", IMUToCSV) are the same as IMUSensor.

## Physics steps ignored at start (the follower snaps to its first spline pose in _ready).
@export var warmup_steps: int = 5

var _prev_pos: Vector3
var _prev_basis: Basis
var _have_prev: bool = false
var _have_vel: bool = false
var _steps: int = 0


func _on_ready() -> void:
	# No rigid body needed
	_accel_bias_instability_mps2 = accel_bias_instability_std_mps2 * SensorUtils.gaussian3()
	_gyro_bias_instability_rps = gyro_bias_instability_std_rps * SensorUtils.gaussian3()


func _update_dynamics(dt: float) -> void:
	if dt <= 0.0:
		return
	var pos: Vector3 = global_transform.origin
	var b: Basis = global_transform.basis.orthonormalized()
	_steps += 1
	if not _have_prev or _steps <= warmup_steps:
		_prev_pos = pos
		_prev_basis = b
		_have_prev = true
		_have_vel = false
		return
	var v_world: Vector3 = (pos - _prev_pos) / dt
	# Relative rotation in world frame: M = R_k * R_{k-1}^T ≈ I + [w*dt]x
	var M: Basis = b * _prev_basis.transposed()
	var w_world := Vector3(M.y.z - M.z.y, M.z.x - M.x.z, M.x.y - M.y.x) * (0.5 / dt)
	if _steps % 300 == 0:
		print("IMUKinematic t=%.1fs basis_x %s |w| %.2f deg/s" % [_steps / 300.0, str(b.x), rad_to_deg(w_world.length())])
	if _have_vel:
		_curr_a_world = (v_world - _prev_vel_world) / dt
		_curr_alpha_world = (w_world - _prev_w_world) / dt
	_prev_vel_world = v_world
	_prev_w_world = w_world
	_curr_w_world = w_world
	_have_vel = true
	_prev_pos = pos
	_prev_basis = b


func _sample_sensor(sample_time: float) -> void:
	# The sensor point is this node itself, so no lever-arm terms
	var inv: Basis = global_transform.basis.orthonormalized().inverse()
	var a_specific_world: Vector3 = _curr_a_world - gravity_vec * g
	_update_bias_instability()

	accel_sample_mps2 = inv * a_specific_world
	accel_sample_mps2 += _accel_bias_instability_mps2
	accel_sample_mps2 += SensorUtils.gaussian3() * accel_noise_std_mps2

	gyro_sample_rps = inv * _curr_w_world
	gyro_sample_rps += _gyro_bias_instability_rps
	gyro_sample_rps += SensorUtils.gaussian3() * gyro_noise_std_rps

	sample.emit({
		"t_s": sample_time,
		"accelerations": output_frame.local_to_frame(accel_sample_mps2),
		"angular_velocities": output_frame.local_to_frame(gyro_sample_rps)
	})
