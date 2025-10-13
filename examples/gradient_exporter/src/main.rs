use log::LevelFilter;
use log::info;

#[tokio::main]
async fn main() {
    env_logger::Builder::from_default_env()
        .target(env_logger::Target::Stdout)
        .format_timestamp_micros()
        .filter(None, LevelFilter::Info)
        .parse_default_env()
        .init();

    info!("dskflmkdmlfk");
}
