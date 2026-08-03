//! Loads an image, runs COCO SSD MobileNet v2 over it, and draws the boxes.
//!
//!   cargo run -p makepad-example-coco-ssd -- <image> [model-dir]
//!
//! Defaults to `examples/coco_ssd/assets/scene.jpg` and
//! `examples/coco_ssd/model`.

use makepad_widgets::*;

use crate::image_io;
use crate::overlay::{class_color, draw_detections, rgba8_to_bgra_u32, Canvas};
use crate::ssd::{CocoSsd, Detection};

app_main!(App);

script_mod! {
    use mod.prelude.widgets.*
    use mod.widgets.*

    startup() do #(App::script_component(vm)){
        ui: Root{
            main_window := Window{
                body +: {
                    main_view := View{
                        width: Fill
                        height: Fill
                        flow: Down
                        spacing: 10
                        padding: 14

                        Label{
                            text: "COCO object detection"
                            draw_text.text_style.font_size: 18
                        }

                        status_label := Label{
                            text: "Loading..."
                            draw_text.text_style.font_size: 10
                            draw_text.color: #999
                        }

                        controls := View{
                            width: Fill
                            height: Fit
                            flow: Right
                            spacing: 8

                            reload_btn := Button{ text: "Reload" }
                            toggle_btn := Button{ text: "Hide boxes" }
                        }

                        image_host := View{
                            width: Fill
                            height: Fill
                            align: Center
                            scene_image := Image{
                                width: Fill
                                height: Fill
                                fit: ImageFit.Smallest
                            }
                        }

                        found_label := Label{
                            text: ""
                            draw_text.text_style.font_size: 9
                            draw_text.color: #888
                        }
                    }
                }
            }
        }
    }
}

#[derive(Script, ScriptHook)]
pub struct App {
    #[live]
    ui: WidgetRef,
    #[rust]
    state: AppState,
}

#[derive(Default)]
struct AppState {
    image_path: String,
    model_dir: String,
    model: Option<CocoSsd>,
    source: Option<image_io::DecodedImage>,
    detections: Vec<Detection>,
    show_boxes: bool,
}

impl App {
    fn args() -> (String, String) {
        let mut args = std::env::args().skip(1).filter(|a| !a.starts_with('-'));
        let image = args
            .next()
            .unwrap_or_else(|| "examples/coco_ssd/assets/scene.jpg".to_string());
        let model = args
            .next()
            .unwrap_or_else(|| "examples/coco_ssd/model".to_string());
        (image, model)
    }

    fn reload(&mut self, cx: &mut Cx) {
        let (image_path, model_dir) = Self::args();
        self.state.image_path = image_path;
        self.state.model_dir = model_dir;
        self.state.detections.clear();

        let bytes = match std::fs::read(&self.state.image_path) {
            Ok(b) => b,
            Err(e) => {
                self.state.source = None;
                self.set_status(
                    cx,
                    &format!(
                        "cannot read image {}: {e}\nusage: <image.jpg> [model-dir]",
                        self.state.image_path
                    ),
                );
                return;
            }
        };
        match image_io::decode(&bytes) {
            Ok(img) => self.state.source = Some(img),
            Err(e) => {
                self.state.source = None;
                self.set_status(cx, &format!("cannot decode {}: {e}", self.state.image_path));
                return;
            }
        }

        if self.state.model.is_none() {
            match CocoSsd::load(&self.state.model_dir) {
                Ok(m) => self.state.model = Some(m),
                Err(e) => {
                    self.present(cx);
                    self.set_status(cx, &format!("showing the image without detections: {e}"));
                    return;
                }
            }
        }

        self.run_inference(cx);
    }

    fn run_inference(&mut self, cx: &mut Cx) {
        let (Some(model), Some(img)) = (self.state.model.as_ref(), self.state.source.as_ref())
        else {
            return;
        };

        let started = std::time::Instant::now();
        let result = model.detect(&img.rgb, img.width, img.height);
        let elapsed = started.elapsed();

        let summary = match &result {
            Ok(found) if found.is_empty() => format!(
                "{} · {}x{} · {:.1} ms · nothing above {:.2}",
                model.name(),
                img.width,
                img.height,
                elapsed.as_secs_f32() * 1000.0,
                model.params.min_score
            ),
            Ok(found) => format!(
                "{} · {}x{} · {:.1} ms · {} object(s) from {} anchors",
                model.name(),
                img.width,
                img.height,
                elapsed.as_secs_f32() * 1000.0,
                found.len(),
                model.num_anchors()
            ),
            Err(e) => format!("inference failed: {e}"),
        };

        self.state.detections = result.unwrap_or_default();
        self.present(cx);
        self.set_status(cx, &summary);
        self.update_found(cx);
    }

    fn present(&mut self, cx: &mut Cx) {
        let Some(img) = self.state.source.as_ref() else {
            return;
        };

        let mut rgba = Vec::with_capacity(img.width * img.height * 4);
        for px in img.rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }

        if self.state.show_boxes {
            let mut canvas = Canvas {
                pixels: &mut rgba,
                width: img.width,
                height: img.height,
            };
            draw_detections(&mut canvas, &self.state.detections);
        }

        let texture = Texture::new_with_format(
            cx,
            TextureFormat::VecBGRAu8_32 {
                data: Some(rgba8_to_bgra_u32(&rgba)),
                width: img.width,
                height: img.height,
                updated: TextureUpdated::Full,
            },
        );
        self.ui
            .image(cx, ids!(scene_image))
            .set_texture(cx, Some(texture));
        self.ui.redraw(cx);
    }

    fn update_found(&self, cx: &mut Cx) {
        let parts: Vec<String> = self
            .state
            .detections
            .iter()
            .map(|d| {
                let c = class_color(d.class_id);
                format!("{} {:.0}% (#{:02X}{:02X}{:02X})", d.label, d.score * 100.0, c[0], c[1], c[2])
            })
            .collect();
        self.ui
            .label(cx, ids!(found_label))
            .set_text(cx, &parts.join("   "));
    }

    fn set_status(&mut self, cx: &mut Cx, text: &str) {
        self.ui.label(cx, ids!(status_label)).set_text(cx, text);
    }
}

impl MatchEvent for App {
    fn handle_actions(&mut self, cx: &mut Cx, actions: &Actions) {
        if self.ui.button(cx, ids!(reload_btn)).clicked(actions) {
            self.reload(cx);
        }
        if self.ui.button(cx, ids!(toggle_btn)).clicked(actions) {
            self.state.show_boxes = !self.state.show_boxes;
            let label = if self.state.show_boxes {
                "Hide boxes"
            } else {
                "Show boxes"
            };
            self.ui.button(cx, ids!(toggle_btn)).set_text(cx, label);
            self.present(cx);
        }
    }
}

impl AppMain for App {
    fn script_mod(vm: &mut ScriptVm) -> ScriptValue {
        crate::makepad_widgets::script_mod(vm);
        self::script_mod(vm)
    }

    fn handle_event(&mut self, cx: &mut Cx, event: &Event) {
        self.match_event(cx, event);
        self.ui.handle_event(cx, event, &mut Scope::empty());

        if let Event::Startup = event {
            self.state.show_boxes = true;
            self.reload(cx);
        }
    }
}
