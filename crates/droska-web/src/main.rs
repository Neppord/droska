mod api;
mod app;
mod chat_view;
mod eval_view;
mod file_view;
mod format;
mod highlight;
mod mikado_graph;
mod mikado_view;
mod sidebar;
mod ticket_view;
mod tool_form;
mod tools_view;

fn main() {
    console_error_panic_hook::set_once();
    leptos::mount::mount_to_body(app::App);
}
