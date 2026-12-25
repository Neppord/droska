use leptos::prelude::*;

pub const DEFAULT_SIDEBAR_WIDTH: f64 = 300.0;
pub const MIN_SIDEBAR_WIDTH: f64 = 160.0;
pub const MAX_SIDEBAR_WIDTH: f64 = 640.0;

#[derive(Clone, Copy)]
pub struct SidebarState {
    pub open: RwSignal<bool>,
    pub width: RwSignal<f64>,
}

impl SidebarState {
    pub fn new() -> Self {
        Self {
            open: RwSignal::new(true),
            width: RwSignal::new(DEFAULT_SIDEBAR_WIDTH),
        }
    }

    pub fn toggle(self) {
        self.open.update(|v| *v = !*v);
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn set_width(self, raw: f64) {
        self.width.set(clamp_sidebar_width(raw));
    }

    pub fn reset_width(self) {
        self.width.set(DEFAULT_SIDEBAR_WIDTH);
    }
}

pub fn clamp_sidebar_width(width: f64) -> f64 {
    if !width.is_finite() {
        return DEFAULT_SIDEBAR_WIDTH;
    }
    width.clamp(MIN_SIDEBAR_WIDTH, MAX_SIDEBAR_WIDTH)
}

#[component]
pub fn ResizableSidebar(class: &'static str, children: ChildrenFn) -> impl IntoView {
    let state = expect_context::<SidebarState>();
    let dragging = RwSignal::new(false);

    #[cfg(target_arch = "wasm32")]
    {
        let _move_handle = window_event_listener(leptos::ev::mousemove, move |ev| {
            if dragging.get_untracked() {
                state.set_width(ev.client_x() as f64);
            }
        });
        let _up_handle = window_event_listener(leptos::ev::mouseup, move |_| {
            if dragging.get_untracked() {
                dragging.set(false);
            }
        });
    }

    view! {
        <Show
            when=move || state.open.get()
            fallback=move || view! {
                <button
                    type="button"
                    class="sidebar-expand-rail"
                    title="Show sidebar"
                    aria-label="Show sidebar"
                    on:click=move |_| state.open.set(true)
                >
                    "»"
                </button>
            }
        >
            <aside
                class=class
                style=move || {
                    let w = clamp_sidebar_width(state.width.get()).round() as i32;
                    format!("width: {w}px; flex: 0 0 {w}px;")
                }
            >
                {children()}
            </aside>
            <div
                class=move || {
                    if dragging.get() {
                        "sidebar-resizer dragging"
                    } else {
                        "sidebar-resizer"
                    }
                }
                role="separator"
                aria-orientation="vertical"
                title="Drag to resize · Double-click to reset width"
                on:mousedown=move |ev| {
                    ev.prevent_default();
                    dragging.set(true);
                }
                on:dblclick=move |_| state.reset_width()
            />
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_sidebar_width_bounds_values() {
        assert_eq!(clamp_sidebar_width(80.0), MIN_SIDEBAR_WIDTH);
        assert_eq!(clamp_sidebar_width(350.0), 350.0);
        assert_eq!(clamp_sidebar_width(900.0), MAX_SIDEBAR_WIDTH);
        assert_eq!(clamp_sidebar_width(f64::NAN), DEFAULT_SIDEBAR_WIDTH);
    }
}
