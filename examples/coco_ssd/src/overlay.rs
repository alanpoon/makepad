//! Draws detection boxes into the RGBA pixels before they become a texture.

use crate::ssd::Detection;

pub struct Canvas<'a> {
    pub pixels: &'a mut [u8],
    pub width: usize,
    pub height: usize,
}

impl<'a> Canvas<'a> {
    pub fn blend(&mut self, x: i64, y: i64, color: [u8; 3], alpha: f32) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let alpha = alpha.clamp(0.0, 1.0);
        let i = (y as usize * self.width + x as usize) * 4;
        for c in 0..3 {
            let dst = self.pixels[i + c] as f32;
            self.pixels[i + c] =
                (dst + (color[c] as f32 - dst) * alpha).round().clamp(0.0, 255.0) as u8;
        }
        self.pixels[i + 3] = 255;
    }

    pub fn fill(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, color: [u8; 3], alpha: f32) {
        for y in y0.floor() as i64..y1.ceil() as i64 {
            for x in x0.floor() as i64..x1.ceil() as i64 {
                self.blend(x, y, color, alpha);
            }
        }
    }

    /// Hollow rectangle of the given thickness, drawn inside the bounds.
    pub fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, color: [u8; 3], thickness: f32) {
        let t = thickness.max(1.0);
        self.fill(x0, y0, x1, y0 + t, color, 1.0);
        self.fill(x0, y1 - t, x1, y1, color, 1.0);
        self.fill(x0, y0, x0 + t, y1, color, 1.0);
        self.fill(x1 - t, y0, x1, y1, color, 1.0);
    }
}

/// Stable per-class color, so the same class keeps its hue across frames.
pub fn class_color(class_id: usize) -> [u8; 3] {
    // golden-ratio hue stepping keeps neighbouring ids far apart
    let hue = (class_id as f32 * 0.61803398875).fract() * 6.0;
    let sector = hue.floor() as i32;
    let f = hue - sector as f32;
    let (max, mid, min) = (255.0f32, 90.0 + 130.0 * f, 70.0f32);
    let rmid = 220.0 - 130.0 * f;
    match sector.rem_euclid(6) {
        0 => [max as u8, mid as u8, min as u8],
        1 => [rmid as u8, max as u8, min as u8],
        2 => [min as u8, max as u8, mid as u8],
        3 => [min as u8, rmid as u8, max as u8],
        4 => [mid as u8, min as u8, max as u8],
        _ => [max as u8, min as u8, rmid as u8],
    }
}

/// Box plus a solid header bar whose width tracks the score, so confidence is
/// readable without text rendering.
pub fn draw_detections(canvas: &mut Canvas, detections: &[Detection]) {
    let w = canvas.width as f32;
    let h = canvas.height as f32;
    let scale = (w.min(h) / 512.0).max(1.0);

    for d in detections {
        let color = class_color(d.class_id);
        let (x0, y0) = (d.left * w, d.top * h);
        let (x1, y1) = (d.right * w, d.bottom * h);
        canvas.rect(x0, y0, x1, y1, color, 3.0 * scale);

        // translucent wash so overlapping boxes stay distinguishable
        canvas.fill(x0, y0, x1, y1, color, 0.10);

        // header bar above the box, length proportional to the score
        let bar_h = 6.0 * scale;
        let bar_w = (x1 - x0) * d.score.clamp(0.0, 1.0);
        canvas.fill(x0, (y0 - bar_h).max(0.0), x0 + bar_w, y0, color, 1.0);
    }
}

pub fn rgba8_to_bgra_u32(pixels: &[u8]) -> Vec<u32> {
    pixels
        .chunks_exact(4)
        .map(|px| (px[3] as u32) << 24 | (px[0] as u32) << 16 | (px[1] as u32) << 8 | px[2] as u32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::labels::label_for;

    fn det(class_id: usize, score: f32, l: f32, t: f32, r: f32, b: f32) -> Detection {
        Detection { class_id, label: label_for(class_id), score, left: l, top: t, right: r, bottom: b }
    }

    #[test]
    fn draws_a_box_edge_but_leaves_the_middle_mostly_alone() {
        let (w, h) = (64usize, 64usize);
        let mut px = vec![0u8; w * h * 4];
        let mut c = Canvas { pixels: &mut px, width: w, height: h };
        draw_detections(&mut c, &[det(1, 1.0, 0.25, 0.25, 0.75, 0.75)]);

        let at = |x: usize, y: usize| px[(y * w + x) * 4];
        assert!(at(16, 16) > 0, "top-left corner of the box should be drawn");
        assert_eq!(at(2, 2), 0, "outside the box stays untouched");
        // the interior only gets the faint wash
        assert!(at(32, 32) > 0 && at(32, 32) < at(16, 16));
    }

    #[test]
    fn boxes_outside_the_frame_do_not_panic() {
        let (w, h) = (32usize, 32usize);
        let mut px = vec![0u8; w * h * 4];
        let mut c = Canvas { pixels: &mut px, width: w, height: h };
        draw_detections(&mut c, &[det(1, 1.0, -2.0, -2.0, -1.0, -1.0), det(2, 1.0, 5.0, 5.0, 9.0, 9.0)]);
    }

    #[test]
    fn classes_get_distinct_colors() {
        let colors: Vec<[u8; 3]> = (1..8).map(class_color).collect();
        for i in 0..colors.len() {
            for j in i + 1..colors.len() {
                assert_ne!(colors[i], colors[j], "classes {i} and {j} share a color");
            }
        }
    }

    #[test]
    fn score_scales_the_header_bar() {
        let (w, h) = (64usize, 64usize);
        let count = |score: f32| {
            let mut px = vec![0u8; w * h * 4];
            let mut c = Canvas { pixels: &mut px, width: w, height: h };
            draw_detections(&mut c, &[det(1, score, 0.1, 0.5, 0.9, 0.9)]);
            // count lit pixels in the bar row just above the box
            let y = (0.5 * h as f32) as usize - 1;
            (0..w).filter(|x| px[(y * w + x) * 4] > 0).count()
        };
        assert!(count(1.0) > count(0.25));
    }

    #[test]
    fn packs_bgra_texels() {
        assert_eq!(rgba8_to_bgra_u32(&[10, 20, 30, 255]), vec![0xFF_0A_14_1E]);
    }
}
