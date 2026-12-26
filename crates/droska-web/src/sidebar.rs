use leptos::html::Div;
use leptos::prelude::*;

pub const DEFAULT_SIDEBAR_WIDTH: f64 = 290.0;
pub const MIN_SIDEBAR_WIDTH: f64 = 160.0;
pub const MAX_SIDEBAR_WIDTH: f64 = 640.0;

pub const DEFAULT_HORIZONTAL_HEIGHT: f64 = 240.0;
pub const MIN_HORIZONTAL_HEIGHT: f64 = 120.0;
pub const MAX_HORIZONTAL_HEIGHT: f64 = 520.0;

pub const DEFAULT_MID_SPLIT_PCT: f64 = 50.0;
pub const MIN_MID_SPLIT_PCT: f64 = 20.0;
pub const MAX_MID_SPLIT_PCT: f64 = 80.0;

#[cfg(target_arch = "wasm32")]
pub const VERTICAL_GUTTER_W: f64 = 16.0;
#[cfg(target_arch = "wasm32")]
pub const HORIZONTAL_GUTTER_H: f64 = 16.0;

#[cfg(target_arch = "wasm32")]
const DOCK_LAYOUT_STORAGE_KEY: &str = "droska.dock_layout.v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrawerId {
    Files,
    Tools,
    Mikado,
    Tickets,
    Eval,
    Chat,
}

impl DrawerId {
    pub const ALL: [Self; 6] = [
        Self::Files,
        Self::Tools,
        Self::Mikado,
        Self::Tickets,
        Self::Eval,
        Self::Chat,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Files => "Files",
            Self::Tools => "Tools",
            Self::Mikado => "Mikado",
            Self::Tickets => "Tickets",
            Self::Eval => "Eval",
            Self::Chat => "Chat",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Files => "files",
            Self::Tools => "tools",
            Self::Mikado => "mikado",
            Self::Tickets => "tickets",
            Self::Eval => "eval",
            Self::Chat => "chat",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "files" => Some(Self::Files),
            "tools" => Some(Self::Tools),
            "mikado" => Some(Self::Mikado),
            "tickets" => Some(Self::Tickets),
            "eval" => Some(Self::Eval),
            "chat" => Some(Self::Chat),
            _ => None,
        }
    }

    fn default_zone(self) -> DockZone {
        match self {
            Self::Files | Self::Tools => DockZone::LeftTop,
            Self::Mikado | Self::Tickets | Self::Eval => DockZone::RightTop,
            Self::Chat => DockZone::TopCenter,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DockZone {
    LeftTop,
    LeftBottom,
    RightTop,
    RightBottom,
    TopCenter,
    BottomCenter,
}

impl DockZone {
    pub const ALL: [Self; 6] = [
        Self::LeftTop,
        Self::LeftBottom,
        Self::RightTop,
        Self::RightBottom,
        Self::TopCenter,
        Self::BottomCenter,
    ];

    pub fn index(self) -> usize {
        match self {
            Self::LeftTop => 0,
            Self::LeftBottom => 1,
            Self::RightTop => 2,
            Self::RightBottom => 3,
            Self::TopCenter => 4,
            Self::BottomCenter => 5,
        }
    }

    pub fn is_horizontal(self) -> bool {
        matches!(self, Self::TopCenter | Self::BottomCenter)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::LeftTop => "Top Left",
            Self::LeftBottom => "Bottom Left",
            Self::RightTop => "Top Right",
            Self::RightBottom => "Bottom Right",
            Self::TopCenter => "Top Center",
            Self::BottomCenter => "Bottom Center",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::LeftTop => "left_top",
            Self::LeftBottom => "left_bottom",
            Self::RightTop => "right_top",
            Self::RightBottom => "right_bottom",
            Self::TopCenter => "top_center",
            Self::BottomCenter => "bottom_center",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockLayout {
    pub zones: [Vec<DrawerId>; 6],
}

impl Default for DockLayout {
    fn default() -> Self {
        Self {
            zones: [
                vec![DrawerId::Files, DrawerId::Tools],
                Vec::new(),
                vec![DrawerId::Mikado, DrawerId::Tickets, DrawerId::Eval],
                Vec::new(),
                vec![DrawerId::Chat],
                Vec::new(),
            ],
        }
    }
}

impl DockLayout {
    pub fn zone_of(&self, drawer: DrawerId) -> DockZone {
        for zone in DockZone::ALL {
            if self.zones[zone.index()].contains(&drawer) {
                return zone;
            }
        }
        drawer.default_zone()
    }

    pub fn drawers_in(&self, zone: DockZone) -> &[DrawerId] {
        &self.zones[zone.index()]
    }

    pub fn move_drawer(
        &mut self,
        drawer: DrawerId,
        target_zone: DockZone,
        insert_index: Option<usize>,
    ) {
        let old_zone = self.zone_of(drawer);
        let old_pos = self.zones[old_zone.index()]
            .iter()
            .position(|&d| d == drawer);
        if let Some(pos) = old_pos {
            self.zones[old_zone.index()].remove(pos);
        }

        let target = &mut self.zones[target_zone.index()];
        let mut idx = insert_index.unwrap_or(target.len());
        if old_zone == target_zone
            && let Some(pos) = old_pos
            && pos < idx
        {
            idx = idx.saturating_sub(1);
        }
        let clamped = idx.min(target.len());
        target.insert(clamped, drawer);
    }

    pub fn to_json(&self) -> String {
        let mut map = serde_json::Map::new();
        for zone in DockZone::ALL {
            let items = self.zones[zone.index()]
                .iter()
                .map(|d| serde_json::Value::String(d.key().to_owned()))
                .collect();
            map.insert(zone.key().to_owned(), serde_json::Value::Array(items));
        }
        serde_json::Value::Object(map).to_string()
    }

    pub fn from_json(raw: &str) -> Option<Self> {
        let value: serde_json::Value = serde_json::from_str(raw).ok()?;
        let obj = value.as_object()?;
        let mut zones: [Vec<DrawerId>; 6] = Default::default();
        let mut seen = Vec::with_capacity(DrawerId::ALL.len());

        for zone in DockZone::ALL {
            if let Some(arr) = obj.get(zone.key()).and_then(|v| v.as_array()) {
                for entry in arr {
                    if let Some(key) = entry.as_str()
                        && let Some(drawer) = DrawerId::from_key(key)
                        && !seen.contains(&drawer)
                    {
                        seen.push(drawer);
                        zones[zone.index()].push(drawer);
                    }
                }
            }
        }
        for drawer in DrawerId::ALL {
            if !seen.contains(&drawer) {
                zones[drawer.default_zone().index()].push(drawer);
            }
        }
        Some(Self { zones })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DropTarget {
    pub zone: DockZone,
    pub insert_index: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TabDragState {
    pub drawer: DrawerId,
    pub start_x: f64,
    pub start_y: f64,
    pub client_x: f64,
    pub client_y: f64,
    pub active: bool,
    pub target: Option<DropTarget>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MainView {
    Files,
    Tools,
    Mikado,
    Tickets,
    Eval,
}

impl MainView {
    pub fn as_hash(self) -> &'static str {
        match self {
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
            _ => Self::Files,
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn element_client_rect(el: &leptos::wasm_bindgen::JsValue) -> Option<(f64, f64, f64, f64)> {
    use leptos::wasm_bindgen::{JsCast, JsValue};
    use leptos::web_sys::js_sys::{Function, Reflect};
    let f = Reflect::get(el, &JsValue::from_str("getBoundingClientRect"))
        .ok()?
        .dyn_into::<Function>()
        .ok()?;
    let rect = f.call0(el).ok()?;
    let left = Reflect::get(&rect, &JsValue::from_str("left"))
        .ok()?
        .as_f64()?;
    let top = Reflect::get(&rect, &JsValue::from_str("top"))
        .ok()?
        .as_f64()?;
    let width = Reflect::get(&rect, &JsValue::from_str("width"))
        .ok()?
        .as_f64()?;
    let height = Reflect::get(&rect, &JsValue::from_str("height"))
        .ok()?
        .as_f64()?;
    Some((left, top, width, height))
}

#[cfg(target_arch = "wasm32")]
fn load_storage_item(key: &str) -> Option<String> {
    use leptos::wasm_bindgen::{JsCast, JsValue};
    use leptos::web_sys::js_sys::{Function, Reflect};
    let win = window();
    let storage = Reflect::get(&win, &JsValue::from_str("localStorage")).ok()?;
    if storage.is_undefined() || storage.is_null() {
        return None;
    }
    let get_item = Reflect::get(&storage, &JsValue::from_str("getItem"))
        .ok()?
        .dyn_into::<Function>()
        .ok()?;
    get_item
        .call1(&storage, &JsValue::from_str(key))
        .ok()?
        .as_string()
}

#[cfg(target_arch = "wasm32")]
fn save_storage_item(key: &str, value: &str) {
    use leptos::wasm_bindgen::{JsCast, JsValue};
    use leptos::web_sys::js_sys::{Function, Reflect};
    let win = window();
    let Ok(storage) = Reflect::get(&win, &JsValue::from_str("localStorage")) else {
        return;
    };
    if storage.is_undefined() || storage.is_null() {
        return;
    }
    let Ok(set_item) = Reflect::get(&storage, &JsValue::from_str("setItem"))
        .and_then(|v| v.dyn_into::<Function>())
    else {
        return;
    };
    let _ = set_item.call2(&storage, &JsValue::from_str(key), &JsValue::from_str(value));
}

fn load_initial_layout() -> DockLayout {
    #[cfg(target_arch = "wasm32")]
    {
        if let Some(raw) = load_storage_item(DOCK_LAYOUT_STORAGE_KEY)
            && let Some(parsed) = DockLayout::from_json(&raw)
        {
            return parsed;
        }
    }
    DockLayout::default()
}

#[cfg(target_arch = "wasm32")]
fn persist_layout(layout: &DockLayout) {
    save_storage_item(DOCK_LAYOUT_STORAGE_KEY, &layout.to_json());
}

#[derive(Clone, Copy)]
pub struct SidebarState {
    pub layout: RwSignal<DockLayout>,
    pub active_in_zone: RwSignal<[Option<DrawerId>; 6]>,
    pub main_view: RwSignal<MainView>,
    pub left_width: RwSignal<f64>,
    pub right_width: RwSignal<f64>,
    pub top_height: RwSignal<f64>,
    pub bottom_height: RwSignal<f64>,
    pub mid_split_pct: RwSignal<f64>,
    pub workbench_ref: NodeRef<Div>,
    pub tab_drag: RwSignal<Option<TabDragState>>,
    pub suppress_tab_click: RwSignal<bool>,
}

impl SidebarState {
    pub fn new(initial_main: MainView) -> Self {
        let initial_layout = load_initial_layout();
        let mut active = [None; 6];
        let primary_left = match initial_main {
            MainView::Tools => DrawerId::Tools,
            _ => DrawerId::Files,
        };
        active[initial_layout.zone_of(primary_left).index()] = Some(primary_left);
        match initial_main {
            MainView::Mikado => {
                active[initial_layout.zone_of(DrawerId::Mikado).index()] = Some(DrawerId::Mikado);
            }
            MainView::Tickets => {
                active[initial_layout.zone_of(DrawerId::Tickets).index()] = Some(DrawerId::Tickets);
            }
            MainView::Eval => {
                active[initial_layout.zone_of(DrawerId::Eval).index()] = Some(DrawerId::Eval);
            }
            _ => {}
        }

        Self {
            layout: RwSignal::new(initial_layout),
            active_in_zone: RwSignal::new(active),
            main_view: RwSignal::new(initial_main),
            left_width: RwSignal::new(DEFAULT_SIDEBAR_WIDTH),
            right_width: RwSignal::new(DEFAULT_SIDEBAR_WIDTH),
            top_height: RwSignal::new(DEFAULT_HORIZONTAL_HEIGHT),
            bottom_height: RwSignal::new(DEFAULT_HORIZONTAL_HEIGHT),
            mid_split_pct: RwSignal::new(DEFAULT_MID_SPLIT_PCT),
            workbench_ref: NodeRef::new(),
            tab_drag: RwSignal::new(None),
            suppress_tab_click: RwSignal::new(false),
        }
    }

    pub fn zone_of(self, drawer: DrawerId) -> DockZone {
        self.layout.with(|l| l.zone_of(drawer))
    }

    pub fn is_drawer_open(self, drawer: DrawerId) -> bool {
        let zone = self.zone_of(drawer);
        self.active_in_zone.with(|a| a[zone.index()] == Some(drawer))
    }

    pub fn is_zone_open(self, zone: DockZone) -> bool {
        self.active_in_zone.with(|a| a[zone.index()].is_some())
    }

    pub fn is_side_vertically_split(self) -> bool {
        (self.is_zone_open(DockZone::LeftTop) && self.is_zone_open(DockZone::LeftBottom))
            || (self.is_zone_open(DockZone::RightTop) && self.is_zone_open(DockZone::RightBottom))
    }

    pub fn toggle_drawer(self, drawer: DrawerId) {
        let zone = self.layout.with_untracked(|l| l.zone_of(drawer));
        self.active_in_zone.update(|active| {
            active[zone.index()] = if active[zone.index()] == Some(drawer) {
                None
            } else {
                Some(drawer)
            };
        });
    }

    pub fn open_drawer(self, drawer: DrawerId) {
        let zone = self.layout.with_untracked(|l| l.zone_of(drawer));
        self.active_in_zone.update(|active| {
            active[zone.index()] = Some(drawer);
        });
    }

    pub fn close_drawer(self, drawer: DrawerId) {
        let zone = self.layout.with_untracked(|l| l.zone_of(drawer));
        self.active_in_zone.update(|active| {
            if active[zone.index()] == Some(drawer) {
                active[zone.index()] = None;
            }
        });
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn move_drawer(self, drawer: DrawerId, target_zone: DockZone, insert_index: Option<usize>) {
        let old_zone = self.layout.with_untracked(|l| l.zone_of(drawer));
        let was_open = self
            .active_in_zone
            .with_untracked(|a| a[old_zone.index()] == Some(drawer));

        self.layout.update(|layout| {
            layout.move_drawer(drawer, target_zone, insert_index);
            #[cfg(target_arch = "wasm32")]
            persist_layout(layout);
        });

        if old_zone != target_zone && was_open {
            self.active_in_zone.update(|active| {
                active[old_zone.index()] = None;
                active[target_zone.index()] = Some(drawer);
            });
        }
    }

    pub fn start_tab_drag(self, drawer: DrawerId, x: f64, y: f64) {
        self.suppress_tab_click.set(false);
        self.tab_drag.set(Some(TabDragState {
            drawer,
            start_x: x,
            start_y: y,
            client_x: x,
            client_y: y,
            active: false,
            target: None,
        }));
    }

    pub fn set_drop_target(self, target: Option<DropTarget>, x: f64, y: f64) {
        self.tab_drag.update(|cur| {
            if let Some(drag) = cur {
                drag.client_x = x;
                drag.client_y = y;
                drag.target = target;
            }
        });
    }

    pub fn is_dragging_active(self) -> bool {
        self.tab_drag.with(|d| d.is_some_and(|s| s.active))
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn set_size(self, zone: DockZone, raw: f64) {
        match zone {
            DockZone::LeftTop | DockZone::LeftBottom => {
                self.left_width.set(clamp_sidebar_width(raw));
            }
            DockZone::RightTop | DockZone::RightBottom => {
                self.right_width.set(clamp_sidebar_width(raw));
            }
            DockZone::TopCenter => self.top_height.set(clamp_horizontal_height(raw)),
            DockZone::BottomCenter => self.bottom_height.set(clamp_horizontal_height(raw)),
        }
    }

    pub fn reset_size(self, zone: DockZone) {
        match zone {
            DockZone::LeftTop | DockZone::LeftBottom => {
                self.left_width.set(DEFAULT_SIDEBAR_WIDTH);
            }
            DockZone::RightTop | DockZone::RightBottom => {
                self.right_width.set(DEFAULT_SIDEBAR_WIDTH);
            }
            DockZone::TopCenter => self.top_height.set(DEFAULT_HORIZONTAL_HEIGHT),
            DockZone::BottomCenter => self.bottom_height.set(DEFAULT_HORIZONTAL_HEIGHT),
        }
    }

    pub fn size_for(self, zone: DockZone) -> f64 {
        match zone {
            DockZone::LeftTop | DockZone::LeftBottom => self.left_width.get(),
            DockZone::RightTop | DockZone::RightBottom => self.right_width.get(),
            DockZone::TopCenter => self.top_height.get(),
            DockZone::BottomCenter => self.bottom_height.get(),
        }
    }
}

pub fn clamp_sidebar_width(width: f64) -> f64 {
    if !width.is_finite() {
        return DEFAULT_SIDEBAR_WIDTH;
    }
    width.clamp(MIN_SIDEBAR_WIDTH, MAX_SIDEBAR_WIDTH)
}

pub fn clamp_horizontal_height(height: f64) -> f64 {
    if !height.is_finite() {
        return DEFAULT_HORIZONTAL_HEIGHT;
    }
    height.clamp(MIN_HORIZONTAL_HEIGHT, MAX_HORIZONTAL_HEIGHT)
}

pub fn clamp_mid_split_pct(pct: f64) -> f64 {
    if !pct.is_finite() {
        return DEFAULT_MID_SPLIT_PCT;
    }
    pct.clamp(MIN_MID_SPLIT_PCT, MAX_MID_SPLIT_PCT)
}

#[component]
pub fn ResizableSidebar(
    class: &'static str,
    drawer: DrawerId,
    children: ChildrenFn,
) -> impl IntoView {
    let state = expect_context::<SidebarState>();
    let dragging = RwSignal::new(false);

    #[cfg(target_arch = "wasm32")]
    {
        let move_handle = window_event_listener(leptos::ev::mousemove, move |ev| {
            if !dragging.get_untracked() {
                return;
            }
            let zone = state.layout.with_untracked(|l| l.zone_of(drawer));
            let Some(wb) = state.workbench_ref.try_get_untracked().flatten() else {
                return;
            };
            let wb_val: &leptos::wasm_bindgen::JsValue = wb.as_ref();
            let Some((left, top, width, height)) = element_client_rect(wb_val) else {
                return;
            };
            let has_left_rail = state.layout.with_untracked(|l| {
                !l.drawers_in(DockZone::LeftTop).is_empty()
                    || !l.drawers_in(DockZone::LeftBottom).is_empty()
            });
            let has_right_rail = state.layout.with_untracked(|l| {
                !l.drawers_in(DockZone::RightTop).is_empty()
                    || !l.drawers_in(DockZone::RightBottom).is_empty()
            });
            let has_top_rail = state
                .layout
                .with_untracked(|l| !l.drawers_in(DockZone::TopCenter).is_empty());
            let has_bottom_rail = state
                .layout
                .with_untracked(|l| !l.drawers_in(DockZone::BottomCenter).is_empty());

            let raw = match zone {
                DockZone::LeftTop | DockZone::LeftBottom => {
                    let rail = if has_left_rail { VERTICAL_GUTTER_W } else { 0.0 };
                    ev.client_x() as f64 - left - rail
                }
                DockZone::RightTop | DockZone::RightBottom => {
                    let rail = if has_right_rail {
                        VERTICAL_GUTTER_W
                    } else {
                        0.0
                    };
                    (left + width - rail) - ev.client_x() as f64
                }
                DockZone::TopCenter => {
                    let rail = if has_top_rail {
                        HORIZONTAL_GUTTER_H
                    } else {
                        0.0
                    };
                    ev.client_y() as f64 - top - rail
                }
                DockZone::BottomCenter => {
                    let rail = if has_bottom_rail {
                        HORIZONTAL_GUTTER_H
                    } else {
                        0.0
                    };
                    (top + height - rail) - ev.client_y() as f64
                }
            };
            state.set_size(zone, raw);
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

    let aside_class = move || {
        let zone = state.zone_of(drawer);
        let mut cls = String::from(class);
        cls.push_str(" slot-drawer");
        match zone {
            DockZone::LeftTop => {
                cls.push_str(" slot-drawer-left");
                if state.is_zone_open(DockZone::LeftBottom) {
                    cls.push_str(" slot-drawer-split-top");
                }
            }
            DockZone::LeftBottom => {
                cls.push_str(" slot-drawer-left");
                if state.is_zone_open(DockZone::LeftTop) {
                    cls.push_str(" slot-drawer-split-bottom");
                }
            }
            DockZone::RightTop => {
                cls.push_str(" slot-drawer-right");
                if state.is_zone_open(DockZone::RightBottom) {
                    cls.push_str(" slot-drawer-split-top");
                }
            }
            DockZone::RightBottom => {
                cls.push_str(" slot-drawer-right");
                if state.is_zone_open(DockZone::RightTop) {
                    cls.push_str(" slot-drawer-split-bottom");
                }
            }
            DockZone::TopCenter => cls.push_str(" slot-drawer-top"),
            DockZone::BottomCenter => cls.push_str(" slot-drawer-bottom"),
        }
        cls
    };

    let aside_style = move || {
        let zone = state.zone_of(drawer);
        match zone {
            DockZone::LeftTop => {
                let w = clamp_sidebar_width(state.size_for(zone)).round() as i32;
                let rows = if state.is_zone_open(DockZone::LeftBottom) {
                    "2 / 5"
                } else {
                    "2 / 9"
                };
                format!("grid-column: 2; grid-row: {rows}; width: {w}px; height: 100%;")
            }
            DockZone::LeftBottom => {
                let w = clamp_sidebar_width(state.size_for(zone)).round() as i32;
                let rows = if state.is_zone_open(DockZone::LeftTop) {
                    "6 / 9"
                } else {
                    "2 / 9"
                };
                format!("grid-column: 2; grid-row: {rows}; width: {w}px; height: 100%;")
            }
            DockZone::RightTop => {
                let w = clamp_sidebar_width(state.size_for(zone)).round() as i32;
                let rows = if state.is_zone_open(DockZone::RightBottom) {
                    "2 / 5"
                } else {
                    "2 / 9"
                };
                format!("grid-column: 6; grid-row: {rows}; width: {w}px; height: 100%;")
            }
            DockZone::RightBottom => {
                let w = clamp_sidebar_width(state.size_for(zone)).round() as i32;
                let rows = if state.is_zone_open(DockZone::RightTop) {
                    "6 / 9"
                } else {
                    "2 / 9"
                };
                format!("grid-column: 6; grid-row: {rows}; width: {w}px; height: 100%;")
            }
            DockZone::TopCenter => {
                let h = clamp_horizontal_height(state.size_for(zone)).round() as i32;
                format!("grid-column: 4; grid-row: 2; width: 100%; height: {h}px;")
            }
            DockZone::BottomCenter => {
                let h = clamp_horizontal_height(state.size_for(zone)).round() as i32;
                format!("grid-column: 4; grid-row: 8; width: 100%; height: {h}px;")
            }
        }
    };

    let resizer_class = move || {
        let zone = state.zone_of(drawer);
        let base = if zone.is_horizontal() {
            "sidebar-resizer sidebar-resizer-horizontal"
        } else {
            "sidebar-resizer"
        };
        if dragging.get() {
            format!("{base} dragging")
        } else {
            base.to_owned()
        }
    };

    let resizer_style = move || {
        let zone = state.zone_of(drawer);
        match zone {
            DockZone::LeftTop => {
                let rows = if state.is_zone_open(DockZone::LeftBottom) {
                    "2 / 5"
                } else {
                    "2 / 9"
                };
                format!("grid-column: 3; grid-row: {rows};")
            }
            DockZone::LeftBottom => {
                let rows = if state.is_zone_open(DockZone::LeftTop) {
                    "6 / 9"
                } else {
                    "2 / 9"
                };
                format!("grid-column: 3; grid-row: {rows};")
            }
            DockZone::RightTop => {
                let rows = if state.is_zone_open(DockZone::RightBottom) {
                    "2 / 5"
                } else {
                    "2 / 9"
                };
                format!("grid-column: 5; grid-row: {rows};")
            }
            DockZone::RightBottom => {
                let rows = if state.is_zone_open(DockZone::RightTop) {
                    "6 / 9"
                } else {
                    "2 / 9"
                };
                format!("grid-column: 5; grid-row: {rows};")
            }
            DockZone::TopCenter => "grid-column: 4; grid-row: 3;".to_owned(),
            DockZone::BottomCenter => "grid-column: 4; grid-row: 7;".to_owned(),
        }
    };

    view! {
        <aside class=aside_class style=aside_style>
            {children()}
        </aside>
        <div
            class=resizer_class
            style=resizer_style
            role="separator"
            aria-orientation=move || {
                if state.zone_of(drawer).is_horizontal() {
                    "horizontal"
                } else {
                    "vertical"
                }
            }
            title="Drag to resize · Double-click to reset size"
            on:mousedown=move |ev| {
                ev.prevent_default();
                dragging.set(true);
            }
            on:dblclick=move |_| {
                let zone = state.layout.with_untracked(|l| l.zone_of(drawer));
                state.reset_size(zone);
            }
        />
    }
}

#[component]
pub fn SideSplitResizer(col: u8) -> impl IntoView {
    let state = expect_context::<SidebarState>();
    let dragging = RwSignal::new(false);

    #[cfg(target_arch = "wasm32")]
    {
        let move_handle = window_event_listener(leptos::ev::mousemove, move |ev| {
            if !dragging.get_untracked() {
                return;
            }
            let Some(wb) = state.workbench_ref.try_get_untracked().flatten() else {
                return;
            };
            let wb_val: &leptos::wasm_bindgen::JsValue = wb.as_ref();
            let Some((_, top, _, height)) = element_client_rect(wb_val) else {
                return;
            };
            let top_used = if state
                .layout
                .with_untracked(|l| !l.drawers_in(DockZone::TopCenter).is_empty())
            {
                HORIZONTAL_GUTTER_H
            } else {
                0.0
            } + if state.is_zone_open(DockZone::TopCenter) {
                state.top_height.get_untracked() + 5.0
            } else {
                0.0
            };
            let bottom_used = if state
                .layout
                .with_untracked(|l| !l.drawers_in(DockZone::BottomCenter).is_empty())
            {
                HORIZONTAL_GUTTER_H
            } else {
                0.0
            } + if state.is_zone_open(DockZone::BottomCenter) {
                state.bottom_height.get_untracked() + 5.0
            } else {
                0.0
            };
            let usable = (height - top_used - bottom_used).max(160.0);
            let pct = ((ev.client_y() as f64 - top - top_used) / usable) * 100.0;
            state.mid_split_pct.set(clamp_mid_split_pct(pct));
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

    view! {
        <div
            class=move || {
                if dragging.get() {
                    "sidebar-resizer sidebar-resizer-horizontal side-split-resizer dragging"
                } else {
                    "sidebar-resizer sidebar-resizer-horizontal side-split-resizer"
                }
            }
            style=format!("grid-column: {col}; grid-row: 5;")
            role="separator"
            aria-orientation="horizontal"
            title="Drag to resize split · Double-click to reset"
            on:mousedown=move |ev| {
                ev.prevent_default();
                dragging.set(true);
            }
            on:dblclick=move |_| state.mid_split_pct.set(DEFAULT_MID_SPLIT_PCT)
        />
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_sidebar_width_and_height_bounds_values() {
        assert_eq!(clamp_sidebar_width(80.0), MIN_SIDEBAR_WIDTH);
        assert_eq!(clamp_sidebar_width(350.0), 350.0);
        assert_eq!(clamp_sidebar_width(900.0), MAX_SIDEBAR_WIDTH);
        assert_eq!(clamp_sidebar_width(f64::NAN), DEFAULT_SIDEBAR_WIDTH);

        assert_eq!(clamp_horizontal_height(40.0), MIN_HORIZONTAL_HEIGHT);
        assert_eq!(clamp_horizontal_height(260.0), 260.0);
        assert_eq!(clamp_horizontal_height(900.0), MAX_HORIZONTAL_HEIGHT);
        assert_eq!(clamp_horizontal_height(f64::INFINITY), DEFAULT_HORIZONTAL_HEIGHT);

        assert_eq!(clamp_mid_split_pct(5.0), MIN_MID_SPLIT_PCT);
        assert_eq!(clamp_mid_split_pct(65.0), 65.0);
        assert_eq!(clamp_mid_split_pct(95.0), MAX_MID_SPLIT_PCT);
        assert_eq!(clamp_mid_split_pct(f64::NAN), DEFAULT_MID_SPLIT_PCT);
    }

    #[test]
    fn main_view_hash_roundtrip() {
        for view in [
            MainView::Files,
            MainView::Tools,
            MainView::Mikado,
            MainView::Tickets,
            MainView::Eval,
        ] {
            assert_eq!(MainView::from_hash(view.as_hash()), view);
        }
        assert_eq!(MainView::from_hash(""), MainView::Files);
        assert_eq!(MainView::from_hash("#chat"), MainView::Files);
        assert_eq!(MainView::from_hash("#unknown"), MainView::Files);
    }

    #[test]
    fn dock_layout_defaults_and_move_reorders_within_and_across_all_six_zones() {
        let mut layout = DockLayout::default();
        assert_eq!(
            layout.drawers_in(DockZone::LeftTop),
            &[DrawerId::Files, DrawerId::Tools]
        );
        assert_eq!(
            layout.drawers_in(DockZone::RightTop),
            &[DrawerId::Mikado, DrawerId::Tickets, DrawerId::Eval]
        );
        assert_eq!(layout.drawers_in(DockZone::TopCenter), &[DrawerId::Chat]);
        for empty in [
            DockZone::LeftBottom,
            DockZone::RightBottom,
            DockZone::BottomCenter,
        ] {
            assert!(layout.drawers_in(empty).is_empty());
        }

        // Reorder within LeftTop
        layout.move_drawer(DrawerId::Tools, DockZone::LeftTop, Some(0));
        assert_eq!(
            layout.drawers_in(DockZone::LeftTop),
            &[DrawerId::Tools, DrawerId::Files]
        );
        // Move forward within RightTop (adjusts for removed earlier index)
        layout.move_drawer(DrawerId::Mikado, DockZone::RightTop, Some(3));
        assert_eq!(
            layout.drawers_in(DockZone::RightTop),
            &[DrawerId::Tickets, DrawerId::Eval, DrawerId::Mikado]
        );

        // Move across all remaining zones
        layout.move_drawer(DrawerId::Tools, DockZone::LeftBottom, Some(0));
        layout.move_drawer(DrawerId::Mikado, DockZone::RightBottom, Some(0));
        layout.move_drawer(DrawerId::Tickets, DockZone::TopCenter, Some(0));
        layout.move_drawer(DrawerId::Eval, DockZone::BottomCenter, Some(0));
        layout.move_drawer(DrawerId::Chat, DockZone::RightBottom, Some(1));

        assert_eq!(layout.zone_of(DrawerId::Files), DockZone::LeftTop);
        assert_eq!(layout.zone_of(DrawerId::Tools), DockZone::LeftBottom);
        assert_eq!(layout.zone_of(DrawerId::Mikado), DockZone::RightBottom);
        assert_eq!(layout.zone_of(DrawerId::Chat), DockZone::RightBottom);
        assert_eq!(layout.zone_of(DrawerId::Tickets), DockZone::TopCenter);
        assert_eq!(layout.zone_of(DrawerId::Eval), DockZone::BottomCenter);
    }

    #[test]
    fn dock_layout_json_roundtrip_and_recovery() {
        let mut layout = DockLayout::default();
        layout.move_drawer(DrawerId::Tools, DockZone::LeftBottom, Some(0));
        layout.move_drawer(DrawerId::Eval, DockZone::BottomCenter, Some(0));
        layout.move_drawer(DrawerId::Tickets, DockZone::TopCenter, Some(0));

        let raw = layout.to_json();
        let restored = DockLayout::from_json(&raw).expect("valid json");
        assert_eq!(restored, layout);

        // Recovery: duplicate + unknown + missing drawers (including legacy 5-drawer JSON missing Chat)
        let messy = r#"{"bottom_center":["eval","eval","bogus"],"left_top":["files"]}"#;
        let recovered = DockLayout::from_json(messy).expect("recovers");
        assert_eq!(recovered.drawers_in(DockZone::BottomCenter), &[DrawerId::Eval]);
        assert_eq!(recovered.drawers_in(DockZone::LeftTop), &[DrawerId::Files, DrawerId::Tools]);
        assert_eq!(
            recovered.drawers_in(DockZone::RightTop),
            &[DrawerId::Mikado, DrawerId::Tickets]
        );
        assert_eq!(recovered.drawers_in(DockZone::TopCenter), &[DrawerId::Chat]);
        for d in DrawerId::ALL {
            let count: usize = DockZone::ALL
                .iter()
                .map(|z| recovered.drawers_in(*z).iter().filter(|x| **x == d).count())
                .sum();
            assert_eq!(count, 1, "drawer {d:?} must appear exactly once");
        }
    }

    #[test]
    fn close_drawer_only_clears_when_drawer_is_active_in_zone() {
        let state = SidebarState::new(MainView::Files);
        assert!(state.is_drawer_open(DrawerId::Files));
        assert!(!state.is_drawer_open(DrawerId::Tools));

        // Tools shares LeftTop with Files; closing Tools must not close Files.
        state.close_drawer(DrawerId::Tools);
        assert!(state.is_drawer_open(DrawerId::Files));

        state.close_drawer(DrawerId::Files);
        assert!(!state.is_drawer_open(DrawerId::Files));

        state.open_drawer(DrawerId::Tools);
        assert!(state.is_drawer_open(DrawerId::Tools));
        state.close_drawer(DrawerId::Tools);
        assert!(!state.is_drawer_open(DrawerId::Tools));
    }
}
