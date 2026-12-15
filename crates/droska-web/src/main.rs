mod api;
mod app;
mod format;
mod sim_view;
mod tool_form;
mod tools_view;

fn main() {
    console_error_panic_hook::set_once();
    leptos::mount::mount_to_body(app::App);
}
