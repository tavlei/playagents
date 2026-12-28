//! Batched radial vehicle dynamics. Python owns all arrays and episode resets.
fn road(track: &[f64; 128], position: f64) -> f64 {
    let i = position as usize;
    let left = track[i % 128];
    left + (position - i as f64) * (track[(i + 1) % 128] - left)
}

/// # Safety
/// All arrays must contain n aligned, non-overlapping rows of the declared types.
#[no_mangle]
pub unsafe extern "C" fn advance(
    n: usize,
    cars: *mut [f64; 4],
    controls: *const [f64; 2],
    tracks: *const [f64; 128],
    rewards: *mut f32,
    off: *mut u8,
    observations: *mut [f32; 7],
    remaining: f32,
) {
    for i in 0..n {
        let [pos, radius, speed, drift] = &mut *cars.add(i);
        let [steer, gas] = *controls.add(i);
        let track = &*tracks.add(i);
        *speed = 0.84 * *speed + 0.16 * (1.0 + gas);
        *drift = 0.62 * *drift + 0.019 * steer;
        *pos += *speed;
        *radius = (*radius + *drift).clamp(0.25, 1.2);
        let center = road(track, *pos);
        let delta = (*radius - center) / 0.115;
        let outside = delta.abs() > 1.0;
        if outside {
            *speed *= 0.35;
        }
        *off.add(i) = outside as u8;
        *rewards.add(i) = (*speed - 0.85 * delta.abs() - 0.04 * (steer * steer)) as f32;
        let ahead = |d| ((road(track, *pos + d) - center) / 0.115) as f32;
        *observations.add(i) = [
            delta as f32,
            (*speed / 2.0) as f32,
            (*drift / 0.05) as f32,
            ahead(1.0),
            ahead(3.0),
            ahead(6.0),
            remaining,
        ];
    }
}
