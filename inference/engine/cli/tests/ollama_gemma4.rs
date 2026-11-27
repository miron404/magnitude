//! Regression against the published Ollama 26B header, without fetching its weights.

use magnitude_artifacts::{ArtifactIdentity, PackageIdentity, TemplatePayload, TokenizerPayload, gguf};
use magnitude_chat::artifacts::{gguf_byte_bpe, gguf_templates};
use magnitude_chat::{ByteBpeTokenizer, ChatRequest, ReasoningIntent, TemplateSelection, TokenId};
use magnitude_family_gemma4::inspect_components;

#[test]
#[ignore = "requires MAGNITUDE_OLLAMA_GEMMA4_HEADER; downloaded and verified by Linux CI"]
fn ollama_gemma4_text_definition_and_prompt() {
    let path = std::env::var_os("MAGNITUDE_OLLAMA_GEMMA4_HEADER").expect("published GGUF header");
    let mut header = gguf::read_header(std::fs::read(path).unwrap()).unwrap();
    let identity = PackageIdentity {
        target: ArtifactIdentity([7; 32]),
        projector: None,
    };
    let definition = inspect_components(&header, None, identity).unwrap();
    assert!(definition.vision.is_none());
    assert_eq!(definition.decoder.blocks.len(), 30);
    assert_eq!(definition.decoder.vocabulary, 262_144);

    let tokenizer = TokenizerPayload::from_directory(&header);
    let templates = TemplatePayload::from_directory(&header, "Ollama GGUF").unwrap();
    assert!(templates.sources.is_empty());
    let bundle = gguf_templates(&templates, &tokenizer).unwrap();
    let tokenizer = ByteBpeTokenizer::new(gguf_byte_bpe(&tokenizer, "test".into()).unwrap()).unwrap();
    let mut request = ChatRequest::new(vec![serde_json::json!({"role": "user", "content": "Hi"})], 0);
    request.reasoning = ReasoningIntent::Disabled;
    let prompt = bundle.render_prompt(&request, &TemplateSelection::default()).unwrap();
    assert_eq!(prompt, "<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
    let tokens = tokenizer.encode_sequence(&prompt).unwrap().tokens;
    assert_eq!(&tokens[..2], &[TokenId(2), TokenId(105)]);
    assert_eq!(tokens.last(), Some(&TokenId(101)));
    assert!(tokenizer.stop_tokens().contains(&TokenId(106)));

    let mut unbound = header.tensor("blk.0.ffn_down.weight").unwrap().clone();
    unbound.name = "blk.0.unexpected.weight".into();
    header.tensors.push(unbound);
    assert!(inspect_components(&header, None, identity).unwrap_err().to_string().contains("blk.0.unexpected.weight"));
    let _ = header.tensors.pop();
    for key in ["gemma4.attention.head_counts", "gemma4.vision.patch_siz"] {
        header.metadata.push(gguf::Metadata {
            name: key.into(),
            value: gguf::Value::Scalar(gguf::Scalar::Unsigned(16)),
        });
        assert_eq!(
            inspect_components(&header, None, identity).unwrap_err().to_string(),
            format!("unknown metadata [\"{key}\"]"),
        );
        let _ = header.metadata.pop();
    }
}
