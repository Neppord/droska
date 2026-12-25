use leptos::prelude::*;

pub const DEFAULT_SIDEBAR_WIDTH: f64 = 290.0;
pub const MIN_SIDEBAR_WIDTH: f64 = 160.0;
pub const MAX_SIDEBAR_WIDTH: f64 = 640.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeftDrawer {
    Files,
    Tools,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RightDrawer {
    Mikado,
    Tickets,
    Eval,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MainView {
    Chat,
    Files,
    Tools,
    Mikado,
    Tickets,
    Eval,
}

impl MainView {
    pub fn as_hash(self) -> &'static str {
        match self {
            Self::Chat => "#chat",
            Self::Files => "#files",
            Self::Tools => "#tools",
            Self::Mikado => "#mikado",
            Self::Tickets => "#tickets",
            Self::Eval => "#eval",
        }
    }

    pub fn from_hash(hash: &str) -> Self {
        match hash.trim().trim_start_matches('#').to_ascii_lowercase().as_str() {
            "files" => Self::Files,
            "tools" => Self::Tools,
            "mikado" => Self::Mikado,
            "tickets" => Self::Tickets,
            "eval" => Self::Eval,
            _ => Self::Chat,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawerSide {
    Left,
    Right,
}

#[derive(Clone, Copy)]
pub struct SidebarState {
    pub left_drawer: RwSignal<Option<LeftDrawer>>,
    pub right_drawer: RwSignal<Option<RightDrawer>>,
    pub main_view: RwSignal<MainView>,
    pub left_width: RwSignal<f64>,
    pub right_width: RwSignal<f64>,
}

impl SidebarState {
    pub fn new(initial_main: MainView) -> Self {
        let initial_right = match initial_main {
            MainView::Mikado => Some(RightDrawer::Mikado),
            MainView::Tickets => Some(RightDrawer::Tickets),
            MainView::Eval => Some(RightDrawer::Eval),
            _ => None,
        };
        let initial_left = match initial_main {
            MainView::Tools => Some(LeftDrawer::Tools),
            _ => Some(LeftDrawer::Files),
        };
        Self {
            left_drawer: RwSignal::new(initial_left),
            right_drawer: RwSignal::new(initial_right),
            main_view: RwSignal::new(initial_main),
            left_width: RwSignal::new(DEFAULT_SIDEBAR_WIDTH),
            right_width: RwSignal::new(DEFAULT_SIDEBAR_WIDTH),
        }
    }

    pub fn toggle_left(self, drawer: LeftDrawer) {
        self.left_drawer.update(|cur| {
            *cur = if *cur == Some(drawer) {
                None
            } else {
                Some(drawer)
            };
        });
    }

    pub fn toggle_right(self, drawer: RightDrawer) {
        self.right_drawer.update(|cur| {
            *cur = if *cur == Some(drawer) {
                None
            } else {
                Some(drawer)
            };
        });
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn set_width(self, side: DrawerSide, raw: f64) {
        let clamped = clamp_sidebar_width(raw);
        match side {
            DrawerSide::Left => self.left_width.set(clamped),
            DrawerSide::Right => self.right_width.set(clamped),
        }
    }

    pub fn reset_width(self, side: DrawerSide) {
        match side {
            DrawerSide::Left => self.left_width.set(DEFAULT_SIDEBAR_WIDTH),
            DrawerSide::Right => self.right_width.set(DEFAULT_SIDEBAR_WIDTH),
        }
    }

    pub fn width_for(self, side: DrawerSide) -> f64 {
        match side {
            DrawerSide::Left => self.left_width.get(),
            DrawerSide::Right => self.right_width.get(),
        }
    }
}

pub fn clamp_sidebar_width(width: f64) -> f64 {
    if !width.is_finite() {
        return DEFAULT_SIDEBAR_WIDTH;
    }
    width.clamp(MIN_SIDEBAR_WIDTH, MAX_SIDEBAR_WIDTH)
}

#[component]
pub fn ResizableSidebar(
    class: &'static str,
    side: DrawerSide,
    children: ChildrenFn,
) -> impl IntoView {
    let state = expect_context::<SidebarState>();
    let dragging = RwSignal::new(false);

    #[cfg(target_arch = "wasm32")]
    {
        let move_handle = window_event_listener(leptos::ev::mousemove, move |ev| {
            if dragging.get_untracked() {
                let x = ev.client_x() as f64;
                let width = match side {
                    DrawerSide::Left => x - 28.0,
                    DrawerSide::Right => {
                        let vw = window()
                            .inner_width()
                            .ok()
                            .and_then(|v| v.as_f64())
                            .unwrap_or(1280.0);
                        (vw - 28.0) - x
                    }
                };
                state.set_width(side, width);
            }
        });
        let up_handle = window_event_listener(leptos::ev::mouseup, move |_| {
            if dragging.get_untracked() {
                dragging.set(false);
            }
        });
        on_cleanup(move || {
            move_handle.remove();
            up_handle.remove();
        });
    }

    let drawer_order = match side {
        DrawerSide::Left => 2,
        DrawerSide::Right => 6,
    };
    let resizer_order = match side {
        DrawerSide::Left => 3,
        DrawerSide::Right => 5,
    };
    let side_cls = match side {
        DrawerSide::Left => "slot-drawer slot-drawer-left",
        DrawerSide::Right => "slot-drawer slot-drawer-right",
    };

    view! {
        <aside
            class=format!("{class} {side_cls}")
            style=move || {
                let w = clamp_sidebar_width(state.width_for(side)).round() as i32;
                format!("width: {w}px; flex: 0 0 {w}px; order: {drawer_order};")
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
            style=format!("order: {resizer_order};")
            role="separator"
            aria-orientation="vertical"
            title="Drag to resize · Double-click to reset width"
            on:mousedown=move |ev| {
                ev.prevent_default();
                dragging.set(true);
            }
            on:dblclick=move |_| state.reset_width(side)
        />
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

    #[test]
    fn main_view_hash_roundtrip() {
        for view in [
            MainView::Chat,
            MainView::Files,
            MainView::Tools,
            MainView::Mikado,
            MainView::Tickets,
            MainView::Eval,
        ] {
            assert_eq!(MainView::from_hash(view.as_hash()), view);
        }
        assert_eq!(MainView::from_hash(""), MainView::Chat);
        assert_eq!(MainView::from_hash("#unknown"), MainView::Chat);
    }
}
