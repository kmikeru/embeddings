#[macro_use] extern crate rocket;
#[macro_use] extern crate lazy_static;

use std::sync::Mutex;
use rocket::{request, serde::{Deserialize, Serialize, json::Json}};
use fastembed::{TextEmbedding, InitOptions, EmbeddingModel};

#[derive(Debug, Deserialize, Clone)]
#[serde(untagged)]
enum Input {
    Single(String),
    Multiple(Vec<String>),
}

impl Input {
    fn to_vec(&self) -> Vec<String> {
        match self {
            Input::Single(s) => vec![s.clone()],
            Input::Multiple(v) => v.clone(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct EmbeddingRequest {
    model: String,
    input: Input,
    #[serde(default)]
    encoding_format: String,
}

#[derive(Debug, Serialize)]
struct EmbeddingResponse {
    object: String,
    data: Vec<EmbeddingData>,
    model: String,
}

#[derive(Debug, Serialize)]
struct EmbeddingData {
    object: String,
    embedding: Vec<f32>,
    index: usize,
}

lazy_static! {
    static ref MODEL: Mutex<TextEmbedding> = {
        //let model = TextEmbedding::try_new(InitOptions::new(EmbeddingModel::MultilingualE5Small).with_show_download_progress(true))
	    let model = TextEmbedding::try_new(InitOptions::new(EmbeddingModel::ParaphraseMLMiniLML12V2Q))
        .expect("Failed to initialize embedding model");
        println!("Embedding model initialized successfully");
        Mutex::new(model)
    };
}

#[post("/v1/embeddings", format = "json", data = "<request>")]
fn create_embedding(request: Json<EmbeddingRequest>) -> Json<EmbeddingResponse> {
    let mut model = MODEL.lock().unwrap();
    // Your embedding logic here
    let input =request.input.to_vec();
    let embeddings = model.embed(input, None).unwrap();

    let data = embeddings.iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingData {
            object: "embedding".to_string(),
            embedding: embedding.clone(),
            index,
        })
        .collect();

    Json(EmbeddingResponse {
        object: "list".to_string(),
        data: data,
        model: request.model.clone(),
    })
}

#[launch]
fn rocket() -> _ {
    rocket::build().mount("/", routes![create_embedding])
}
