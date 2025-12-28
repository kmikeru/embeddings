
use fastembed::{TextEmbedding, InitOptions, EmbeddingModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Hello, world!");
// With default options
//let mut model = TextEmbedding::try_new(Default::default())?;
let m = EmbeddingModel::ParaphraseMLMiniLML12V2Q; // русский, 384
//let m = EmbeddingModel::MultilingualE5Small; // русский чуть-чуть, 384
// With custom options
let mut model = TextEmbedding::try_new(
    InitOptions::new(m).with_show_download_progress(true),
)?;

let documents = vec![
    "The weather is fine", // 0
    "I went to school", // 1
    "Is it cold outside?", //2
    "Как сегодня погодка?", //3
    "Я пошёл в школу",//4
    "Generate embeddings with the default batch size"//5
    ];

 // Generate embeddings with the default batch size, 256
 let embeddings = model.embed(documents, None)?;

/* println!("Embeddings length: {}", embeddings.len()); // -> Embeddings length: 4
 println!("Embedding dimension: {}", embeddings[0].len()); // -> Embedding dimension: 384
 println!("{:?}", embeddings[0]);
 println!("{:?}", embeddings[1]);*/

 embeddings.iter().enumerate().for_each(|e| {
    embeddings.iter().enumerate().for_each(|j| {
        let d = cosine_distance(e.1, j.1);
        println!("{} {} {}", e.0, j.0, d);
    });
 });

 Ok(())
}


fn cosine_distance(a: &Vec<f32>, b: &Vec<f32>) -> f32 {
    assert_eq!(a.len(), b.len(), "Vectors must have equal length");

    // Compute dot product
    let dot_product: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();

    // Compute magnitudes (L2 norms)
    let magnitude_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let magnitude_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    // Handle edge cases
    if magnitude_a == 0.0 || magnitude_b == 0.0 {
        // If one vector is zero, return maximum distance (1.0)
        return 1.0;
    }

    // Compute cosine similarity
    let cosine_similarity = dot_product / (magnitude_a * magnitude_b);

    // Cosine distance is 1 - cosine similarity
    1.0 - cosine_similarity
}