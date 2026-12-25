use inferrax::Checkpoint;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "emlx-test-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let fixture = Self(dir);
        fixture.json("config.json", json!({
            "model_type":"qwen4_moe", "text_config":{"model_type":"qwen4_moe_text",
                "num_hidden_layers":1,"hidden_size":32,"vocab_size":2},
            "quantization":{"bits":4,"group_size":32,"mode":"affine",
                "emb":{"bits":3,"group_size":32,"mode":"affine"}}
        }));
        fixture
    }

    fn open(&self) -> Result<Checkpoint, String> {
        // SAFETY: the fixture owns its shards. No shard is changed while mapped.
        unsafe { Checkpoint::open(&self.0) }
    }

    fn json(&self, file: &str, value: Value) {
        fs::write(self.0.join(file), value.to_string()).unwrap();
    }

    fn shard(&self, name: &str, header: Value, bytes: &[u8]) {
        let mut header = header.to_string();
        while !header.len().is_multiple_of(8) {
            header.push(' ');
        }
        let mut data = header.len().to_le_bytes().to_vec();
        data.extend_from_slice(header.as_bytes());
        data.extend_from_slice(bytes);
        fs::write(self.0.join(name), data).unwrap();
    }

    fn shards(&self) {
        self.json("model.safetensors.index.json", json!({"weight_map":{
            "emb.weight":"a.safetensors", "emb.scales":"b.safetensors",
            "emb.biases":"b.safetensors"}}));
        let mut data = vec![0_u8; 24];
        // Row 1: column 10 starts at bit 30 and straddles the u32 boundary.
        data[15] = 0xc0;
        data[16] = 1;
        self.shard("a.safetensors", json!({
            "emb.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[0,24]}
        }), &data);
        let params: Vec<_> = [2.0_f32, 0.5, 0.0, -1.0].into_iter().flat_map(f32::to_le_bytes).collect();
        self.shard("b.safetensors", json!({
            "emb.scales":{"dtype":"F32","shape":[2,1],"data_offsets":[0,8]},
            "emb.biases":{"dtype":"F32","shape":[2,1],"data_offsets":[8,16]}
        }), &params);
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn mixed_bit_rows_across_shards_use_their_own_scales_and_biases() {
    let f = Fixture::new();
    f.shards();
    let c = f.open().unwrap();
    assert_eq!(c.row("emb", 0).unwrap(), vec![0.0; 32]);
    let mut expected = vec![-1.0; 32];
    expected[10] = 2.5;
    assert_eq!(c.row("emb", 1).unwrap(), expected);
    assert!(c.row("emb", 2).is_err());
    assert!(c.row("missing", 0).is_err());
}

#[test]
fn shared_cache_skips_row_lookups_and_admits_whole_projections_within_budget() {
    let f = Fixture::new();
    f.shards();
    let mut c = f.open().unwrap();
    let x = [1.; 32];
    let expected = c.linear("emb", &x).unwrap();
    assert_eq!(c.shared_cache_bytes(), 0);
    c.set_shared_cache_bytes(24); // weights fit, parameters don't
    assert_eq!(c.linear("emb", &x).unwrap(), expected);
    assert_eq!(c.shared_cache_bytes(), 0);
    c.set_shared_cache_bytes(4096);
    c.row("emb", 1).unwrap();
    assert_eq!(c.shared_cache_bytes(), 0);
    assert_eq!(c.linear("emb", &x).unwrap(), expected);
    let bytes = c.shared_cache_bytes();
    assert_eq!(bytes, 520); // 24 weight bytes, scales at 256, 8 bias bytes at 512
    assert_eq!(c.linear("emb", &x).unwrap(), expected);
    assert_eq!(c.shared_cache_bytes(), bytes);
    for (budget, retained) in [(519, 0), (520, 520)] {
        c.set_shared_cache_bytes(budget);
        assert_eq!(c.linear("emb", &x).unwrap(), expected);
        assert_eq!(c.shared_cache_bytes(), retained);
    }
    c.set_shared_cache_bytes(0);
    assert_eq!(c.shared_cache_bytes(), 0);
    assert_eq!(c.linear("emb", &x).unwrap(), expected);
}

#[test]
fn cached_shared_matrix_bypasses_weight_staging_without_caching_experts() {
    let f = Fixture::new();
    let n = 32 << 20;
    let mut data = vec![0; n + 8];
    data[n-4..].copy_from_slice(&[7_f32, 2., 3.].map(f32::to_le_bytes).concat());
    f.shard("model.safetensors", json!({
        "head.weight":{"dtype":"F32","shape":[2048,4096],"data_offsets":[0,n]},
        "stack.weight":{"dtype":"F32","shape":[1,1,1],"data_offsets":[n,n+4]},
        "mlp.experts.1.down_proj.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[n+4,n+8]}
    }), &data);
    let mut c = f.open().unwrap();
    c.set_shared_cache_bytes(n);
    assert_eq!(c.expert("stack", 0, &[2.]).unwrap(), [4.]);
    assert_eq!(c.linear("mlp.experts.1.down_proj", &[2.]).unwrap(), [6.]);
    assert_eq!(c.shared_cache_bytes(), 0);
    let before = c.metal_waits();
    for v in [2., -3.] {
        let out = c.linear("head", &[v; 4096]).unwrap();
        assert_eq!(out[2047], 7. * v);
        assert_eq!(c.shared_cache_bytes(), n);
    }
    assert_eq!(c.metal_waits() - before, 2); // otherwise two fragments per call
}

#[test]
fn cached_expert_is_bound_directly_across_reuse_and_eviction() {
    let f = Fixture::new();
    // One packed plane consumes the full staging buffer even before its
    // scales, biases and activations. File offsets need not be aligned.
    let weights = 32 << 20;
    let params = 2 << 20;
    let plane = weights + 2 * params;
    let mut data = vec![0; 1 + 2 * plane];
    data[1] = 3;
    data[1 + weights] = 7;
    let scales = 1 + 2 * weights;
    let biases = scales + 2 * params;
    data[scales..scales+2].copy_from_slice(&0x3f80_u16.to_le_bytes());
    data[scales+params..scales+params+2].copy_from_slice(&0x4000_u16.to_le_bytes());
    data[biases+params..biases+params+2].copy_from_slice(&0x3f80_u16.to_le_bytes());
    f.json("config.json", json!({"model_type":"qwen3_next",
        "quantization":{"bits":4,"group_size":64,"mode":"affine"}}));
    f.shard("model.safetensors", json!({
        "pad":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},
        "p.weight":{"dtype":"U32","shape":[2,8192,1024],"data_offsets":[1,scales]},
        "p.scales":{"dtype":"BF16","shape":[2,8192,128],"data_offsets":[scales,biases]},
        "p.biases":{"dtype":"BF16","shape":[2,8192,128],"data_offsets":[biases,data.len()]}
    }), &data);
    drop(data);
    let mut c = f.open().unwrap();
    c.set_expert_cache_bytes(plane).unwrap();
    let mut x = [0.; 8192];
    x[0] = 1.;
    for (index, expected) in [(0, 3.), (0, 3.), (1, 15.), (0, 3.)] {
        let before = c.metal_waits();
        let y = c.expert("p", index, &x).unwrap();
        assert_eq!(y[0], expected);
        assert!(y[1..].iter().all(|&v| v == 0.));
        assert_eq!(c.metal_waits() - before, 1, "cached plane was restaged");
    }
    let stats = c.expert_stats().unwrap();
    assert_eq!((stats.bytes_read, stats.resident_bytes), (3 * plane, plane));
    assert_eq!((stats.hits, stats.evictions), (1, 2));
    assert_eq!(c.shared_cache_bytes(), 0);
}

#[test]
fn cached_expert_uses_only_selected_packed_rows_across_shards() {
    let f = Fixture::new();
    f.json("model.safetensors.index.json", json!({"weight_map":{
        "gate.weight":"a.safetensors", "gate.scales":"b.safetensors",
        "gate.biases":"b.safetensors"}}));
    let mut data = vec![0x11; 16];
    data.extend([0x22; 16]);
    f.shard("a.safetensors", json!({
        "gate.weight":{"dtype":"U32","shape":[2,1,4],"data_offsets":[0,32]}
    }), &data);
    let params: Vec<_> = [1.0_f32, 3.0, 0.0, -1.0].into_iter().flat_map(f32::to_le_bytes).collect();
    f.shard("b.safetensors", json!({
        "gate.scales":{"dtype":"F32","shape":[2,1,1],"data_offsets":[0,8]},
        "gate.biases":{"dtype":"F32","shape":[2,1,1],"data_offsets":[8,16]}
    }), &params);
    let mut c = f.open().unwrap();
    assert_eq!(c.expert("gate", 1, &[1.;32]).unwrap(), [160.]);
    c.set_expert_cache_bytes(24).unwrap();
    for (expert, value) in [(1, 160.), (1, 160.), (0, 32.)] {
        assert_eq!(c.expert("gate", expert, &[1.;32]).unwrap(), [value]);
    }
    assert!(c.expert("gate", 2, &[1.;32]).is_err());
    // Resolved affine metadata belongs to the stack, not to a particular
    // expert. It must not bypass rank or index checks on a later lookup.
    assert!(c.linear("gate", &[1.;32]).is_err());
    assert!(c.row("gate", 0).is_err());
    assert!(c.expert("gate", usize::MAX, &[1.;32]).is_err());
    let stats = c.expert_stats().unwrap();
    assert_eq!((stats.bytes_read, stats.resident_bytes, stats.hits, stats.evictions), (48, 24, 1, 1));
    c.set_expert_cache_bytes(1).unwrap();
    assert_eq!(c.expert("gate", 1, &[1.;32]).unwrap(), [160.]);
    assert_eq!(c.expert_stats().unwrap().bytes_read, 0);
    c.set_expert_cache_bytes(0).unwrap();
    assert!(c.expert_stats().is_none());
}

#[test]
fn mistral_groups_selected_latent_experts_and_reuses_cached_weights() {
    let f = Fixture::new();
    f.json("config.json", json!({
        "model_type":"mistral_large5", "hidden_size":1, "vocab_size":2,
        "num_hidden_layers":1, "layer_types":["full_attention"], "ffn_layer_types":["moe"],
        "head_dim":1, "v_head_dim":1, "num_attention_heads":1, "num_key_value_heads":1,
        "tie_word_embeddings":false, "num_residual_streams":3, "wide_residual_max_forget":0.5,
        "rms_norm_eps":1e-6, "index_topk":8, "linear_num_key_heads":1, "linear_num_value_heads":1,
        "linear_key_head_dim":1, "linear_value_head_dim":1, "linear_num_householder":1,
        "linear_conv_kernel_dim":2, "scoring_func":"sigmoid", "router_bias_space":"score",
        "norm_topk_prob":true, "use_load_balancing_bias":true, "n_shared_experts":1,
        "activation_tanh_clamp_scale":2., "n_routed_experts":3, "num_experts_per_tok":2,
        "moe_latent_size":1, "routed_scaling_factor":1.
    }));
    let mut header = json!({});
    let mut bytes = vec![];
    let mut add = |name: &str, shape: &[usize], values: &[f32]| {
        let start = bytes.len();
        bytes.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        header[format!("language_model.{name}")] = json!({
            "shape":shape, "dtype":"F32", "data_offsets":[start,bytes.len()]
        });
    };
    add("model.embed_tokens.weight", &[2,1], &[1., -1.]);
    add("lm_head.weight", &[2,1], &[1., -1.]);
    add("model.norm.weight", &[1], &[1.]);
    add("model.wide_residual_readout.read_logit", &[3], &[0.;3]);
    let mut layer = |name: &str, shape: &[usize], values: &[f32]| {
        add(&format!("model.layers.0.{name}"), shape, values);
    };
    for r in ["attention", "ffn"] {
        for op in ["read", "write", "retention"] {
            layer(&format!("{r}_wide_residual.{op}_logit"), &[3], &[0.;3]);
        }
    }
    for name in ["input_layernorm", "post_attention_layernorm", "mlp.shortcut_norm", "mlp.routed_expert_norm"] {
        layer(&format!("{name}.weight"), &[1], &[1.]);
    }
    layer("self_attn.qkv_proj.weight", &[3,1], &[1.;3]);
    layer("self_attn.o_proj.weight", &[1,1], &[1.]);
    layer("mlp.shortcut_wide_residual.read_logit", &[3], &[0.;3]);
    layer("mlp.gate.weight", &[3,1], &[1., 0., -1.]);
    layer("mlp.router_biases", &[3], &[0.;3]);
    for name in ["routed_expert_down_proj", "routed_expert_up_proj", "shared_experts.w1", "shared_experts.w2"] {
        layer(&format!("mlp.{name}.weight"), &[1,1], &[1.]);
    }
    for name in ["w1", "w2"] {
        layer(&format!("mlp.switch_mlp.{name}.weight"), &[3,1,1], &[1., 2., f32::NAN]);
    }
    f.shard("model.safetensors", header, &bytes);
    let mut c = f.open().unwrap();
    let expected = c.decoder().unwrap().step(0).unwrap();
    assert!(expected[0] > expected[1]);
    assert_eq!(c.metal_waits(), 9);
    c.set_expert_cache_bytes(16).unwrap();
    for _ in 0..2 { assert_eq!(c.decoder().unwrap().step(0).unwrap(), expected); }
    let stats = c.expert_stats().unwrap();
    assert_eq!((stats.bytes_read, stats.hits), (16, 4));
}

#[test]
fn rejects_escaping_index_and_truncated_shard() {
    let f = Fixture::new();
    f.json("model.safetensors.index.json", json!({"weight_map":{"x":"../other.safetensors"}}));
    assert!(f.open().err().unwrap().contains("shard name"));
    f.json("model.safetensors.index.json", json!({"weight_map":{"x":"x.safetensors"}}));
    f.shard("x.safetensors", json!({"x":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}}), &[0; 8]);
    assert!(f.open().is_err());
}

#[test]
fn inspect_reports_nested_text_architecture_without_running_a_model() {
    let f = Fixture::new();
    f.shards();
    let result = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .arg("inspect").arg(&f.0).output().unwrap();
    assert!(result.status.success(), "{result:?}");
    let text = String::from_utf8(result.stdout).unwrap();
    for field in ["qwen4_moe_text", "shards=2", "tensors=3"] {
        assert!(text.contains(field), "{text}");
    }
}

#[test]
fn greedy_sampling_is_shared_and_ties_choose_the_first_token() {
    assert_eq!(inferrax::greedy_token(&[-1., 3., 3.]).unwrap(), 1);
    assert!(inferrax::greedy_token(&[]).is_err());
    assert!(inferrax::greedy_token(&[0., f32::NAN]).is_err());
}

#[test]
fn greedy_sampling_preserves_first_maximum_across_chunks_and_tail() {
    let mut logits = [f32::MIN; 67];
    assert_eq!(inferrax::greedy_token(&logits).unwrap(), 0);
    logits[66] = f32::MAX;
    assert_eq!(inferrax::greedy_token(&logits).unwrap(), 66);
    logits[32] = f32::MAX;
    logits[15] = f32::MAX;
    assert_eq!(inferrax::greedy_token(&logits).unwrap(), 15);
    logits[15] = -0.0;
    logits[32] = 0.0;
    logits[66] = 0.0;
    assert_eq!(inferrax::greedy_token(&logits).unwrap(), 15);
}

#[test]
fn greedy_sampling_rejects_non_finite_logits_at_every_position() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for i in 0..67 {
            let mut logits = [0.0; 67];
            logits[1] = f32::MAX;
            logits[i] = bad;
            assert_eq!(inferrax::greedy_token(&logits).unwrap_err(), "non-finite logit");
        }
    }
}

#[test]
fn next_token_cli_uses_fused_projections_and_preserves_convolution_state() {
    let f = Fixture::new();
    f.json("config.json", json!({
        "model_type":"qwen3_next", "num_hidden_layers":1, "hidden_size":2,
        "linear_num_key_heads":1, "linear_num_value_heads":1, "linear_key_head_dim":1,
        "linear_value_head_dim":1, "linear_conv_kernel_dim":2, "vocab_size":2,
        "max_position_embeddings":2, "layer_types":["linear_attention"],
        "tie_word_embeddings":true,"rms_norm_eps":1e-6
    }));
    let mut header = json!({});
    let mut data = Vec::new();
    let mut add = |name: &str, shape: &[usize], values: &[f32]| {
        let start = data.len();
        assert_eq!(shape.iter().product::<usize>(), values.len());
        data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        header[name] = json!({"dtype":"F32", "shape":shape,"data_offsets":[start,data.len()]});
    };
    add("model.embed_tokens.weight", &[2,2], &[1.,0.,0.,1.]);
    add("model.norm.weight", &[2], &[1.,1.]);
    let mut layer = |name: &str, shape: &[usize], values: &[f32]| {
        add(&format!("model.layers.0.{name}"), shape, values);
    };
    layer("input_layernorm.weight", &[2], &[1.,1.]);
    layer("post_attention_layernorm.weight", &[2], &[1.,1.]);
    layer("linear_attn.in_proj_qkvz.weight", &[4,2], &[1.,0.,1.,0.,1.,0.,0.,1.]);
    layer("linear_attn.in_proj_ba.weight", &[2,2], &[0.;4]);
    layer("linear_attn.conv1d.weight", &[3,2,1], &[1.;6]);
    layer("linear_attn.A_log", &[1], &[0.]);
    layer("linear_attn.dt_bias", &[1], &[0.]);
    layer("linear_attn.norm.weight", &[1], &[1.]);
    layer("linear_attn.out_proj.weight", &[2,1], &[2.,0.]);
    for proj in ["gate", "up", "down"] {
        layer(&format!("mlp.{proj}_proj.weight"), &[2,2], &[0.;4]);
    }
    f.shard("model.safetensors", header, &data);
    let run = |prompt: &str| Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .arg("decode").arg(&f.0).args([prompt,"1"]).output().unwrap();
    for (prompt, expected) in [("1", "tokens=[1]"), ("0,1", "tokens=[0]")] {
        let output = run(prompt);
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains(expected), "{output:?}");
    }
    for prompt in ["2", "", "0,0,1", "1,,0"] {
        assert!(!run(prompt).status.success());
    }
    let c = f.open().unwrap();
    let mut streaming = c.decoder().unwrap();
    assert_eq!(streaming.vocab_size(), 2);
    assert_eq!(streaming.context_limit(), 2);
    assert!(c.eos_ids().is_empty());
    streaming.step(0).unwrap();
    let expected = streaming.step(1).unwrap();
    let mut chunked = c.decoder().unwrap();
    assert!(chunked.advance(&[0, 9]).is_err());
    chunked.advance(&[0]).unwrap();
    assert_eq!(chunked.step(1).unwrap(), expected);
    let mut batched = c.decoder().unwrap();
    // Validate the entire input before updating any recurrent state.
    assert!(batched.prefill(&[]).is_err());
    assert!(batched.prefill(&[0, 9]).is_err());
    assert!(batched.prefill(&[1, 0, 1]).is_err());
    assert_eq!(batched.prefill(&[0, 1]).unwrap(), expected);
    assert!(batched.step(0).is_err());

    // Serialized training-time tokenizer settings must not pad a single token
    // or silently crop an overlong request before model validation.
    f.json("tokenizer.json", json!({
        "version":"1.0", "model":{"type":"WordLevel","vocab":{"A":0,"B":1},"unk_token":"A"},
        "pre_tokenizer":{"type":"Whitespace"},
        "truncation":{"direction":"Right","max_length":1,"strategy":"LongestFirst","stride":0},
        "padding":{"strategy":{"Fixed":3},"direction":"Right","pad_to_multiple_of":null,
                   "pad_id":0,"pad_type_id":0,"pad_token":"A"}
    }));
    f.json("generation_config.json", json!({"eos_token_id":[1]}));
    let text = |s: &str| Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .arg("generate").arg(&f.0).args([s, "4"]).output().unwrap();
    let output = text("B");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"B\n");
    assert!(!text("A B A").status.success());

    let bench = |s: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
            .arg("bench-decode").arg(&f.0).args([s, "2"]).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()
    };
    let report = bench("B");
    assert_eq!(report["prompt_ids"], json!([1]));
    assert_eq!(report["output_ids"], json!([1]));
    assert_eq!(report["decode_tokens"], 0);
    assert!(report["decode_tok_s"].is_null());
    let report = bench("A");
    assert_eq!(report["output_ids"], json!([0, 0]));
    assert_eq!(report["decode_tokens"], 1);
    assert!(report["decode_tok_s"].as_f64().unwrap() > 0.);
    assert!(report["ttft_ms"].as_f64().unwrap() >= report["prefill_ms"].as_f64().unwrap());
    // One wait each for QKVZ + BA, attention output, fused SwiGLU, and the tied head.
    assert_eq!(report["prefill_waits"], 4);
    assert_eq!(report["decode_waits"], 4);
    let run = |option: &str| Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .arg("bench-decode").arg(&f.0).args(["A", "2", "--expert-cache-mib", option]).output().unwrap();
    let cached = run("1");
    assert!(cached.status.success(), "{cached:?}");
    let stats: Value = serde_json::from_slice(&cached.stdout).unwrap();
    assert_eq!(stats["expert_cache"]["bytes_read"], 0);
    assert_eq!(stats["output_ids"], report["output_ids"]);
    let shared = Command::new(env!("CARGO_BIN_EXE_inferrax")).arg("bench-decode").arg(&f.0)
        .args(["A", "2", "--shared-cache-mib", "1", "--expert-cache-mib", "1"]).output().unwrap();
    assert!(shared.status.success(), "{shared:?}");
    let stats: Value = serde_json::from_slice(&shared.stdout).unwrap();
    assert_eq!(stats["output_ids"], report["output_ids"]);
    assert!(stats["shared_cache"]["resident_bytes"].as_u64().unwrap() > 0);
    assert_eq!(stats["shared_cache"]["budget_bytes"], 1 << 20);
    for bad in ["-1", "18446744073709551615", "2.5"] { assert!(!run(bad).status.success()); }

    let batch = Command::new(env!("CARGO_BIN_EXE_inferrax")).arg("batch").arg(&f.0)
        .args(["2", "2", "2", "B", "A"]).output().unwrap();
    assert!(batch.status.success(), "{batch:?}");
    let rows: Vec<Value> = String::from_utf8(batch.stdout).unwrap().lines()
        .map(|s| serde_json::from_str(s).unwrap()).collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["output_ids"], json!([1]));
    assert_eq!(rows[1]["output_ids"], json!([0, 0]));
    assert_eq!(rows[0]["text"], "B");

    let measured = |slots: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_inferrax")).arg("bench-batch").arg(&f.0)
            .args(["2", slots, "2", "B", "A", "--shared-cache-mib", "1"]).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let result: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(result["requests"], json!(rows));
        assert_eq!(result["output_tokens"], 3);
        assert!(result["elapsed_ms"].as_f64().unwrap() > 0.);
        assert!(result["output_tok_s"].as_f64().unwrap() > 0.);
        result
    };
    let serial = measured("1");
    let together = measured("2");
    assert_eq!(serial["batched_dispatches"], 0);
    assert_eq!(together["batched_dispatches"], 1);
    assert!(together["metal_waits"].as_u64().unwrap() < serial["metal_waits"].as_u64().unwrap());
}

#[test]
fn failed_projection_invalidates_partial_sequence_but_not_checkpoint() {
    let f = Fixture::new();
    f.json("config.json", json!({
        "model_type":"qwen3_next", "num_hidden_layers":1, "vocab_size":2,
        "hidden_size":1, "layer_types":["linear_attention"],
        "linear_num_key_heads":1, "linear_num_value_heads":1,
        "linear_key_head_dim":1, "linear_value_head_dim":1, "linear_conv_kernel_dim":2
    }));
    f.shard("model.safetensors", json!({
        "model.embed_tokens.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[0,8]},
        "model.layers.0.linear_attn.conv1d.weight":{"dtype":"F32","shape":[1,2,1],"data_offsets":[8,16]}
    }), &[0;16]);
    let c = f.open().unwrap();
    let mut d = c.decoder().unwrap();
    assert!(d.step(0).unwrap_err().contains("input_layernorm"));
    assert!(d.step(1).unwrap_err().contains("cache invalid"));
    assert!(c.decoder().unwrap().step(1).unwrap_err().contains("input_layernorm"));
}

#[test]
fn stacked_expert_selects_one_plane_and_checks_bounds() {
    let f = Fixture::new();
    let data: Vec<_> = [2.0_f32, 3., 5., 7.].into_iter().flat_map(f32::to_le_bytes).collect();
    f.shard("model.safetensors", json!({
        "stack.weight":{"dtype":"F32","shape":[2,1,2],"data_offsets":[0,16]}
    }), &data);
    let c = f.open().unwrap();
    assert_eq!(c.expert("stack", 1, &[1.,2.]).unwrap(), vec![19.]);
    assert_eq!(c.expert("stack", 0, &[1.,2.]).unwrap(), vec![8.]);
    assert!(c.expert("stack", 2, &[1.,2.]).is_err());
    assert!(c.expert("stack", 1, &[1.]).is_err());
    assert!(c.linear("stack", &[1.,2.]).is_err());
}

#[test]
fn large_embedding_tables_are_not_subject_to_projection_output_limits() {
    let f = Fixture::new();
    let rows = 4_194_305;
    let mut data = vec![0; 2 * rows];
    data[2 * rows - 2..].copy_from_slice(&0x3c00_u16.to_le_bytes());
    f.shard("model.safetensors", json!({
        "table.weight":{"dtype":"F16","shape":[rows,1],"data_offsets":[0,2 * rows]}
    }), &data);
    let c = f.open().unwrap();
    assert_eq!(c.row("table", rows - 1).unwrap(), [1.]);
    assert!(c.linear("table", &[1.]).is_err());
}

#[test]
fn ambiguous_norm_layout_and_unsupported_fused_experts_are_not_assumed_to_be_mlx() {
    for fused in [false, true] {
        let f = Fixture::new();
        f.json("config.json", json!({
            "model_type":"qwen3_next", "num_hidden_layers":1, "vocab_size":2,
            "hidden_size":1, "layer_types":["full_attention"],
            "num_attention_heads":1, "num_key_value_heads":1
        }));
        let mut header = json!({
            "model.embed_tokens.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[0,8]}
        });
        let mut bytes = vec![0;8];
        if fused {
            header["model.layers.0.mlp.experts.gate_up_proj"] = json!({
                "dtype":"BF16","shape":[2,2,1],"data_offsets":[8,16]
            });
            bytes.resize(16, 0);
        }
        f.shard("model.safetensors", header, &bytes);
        let c = f.open().unwrap();
        let err = c.decoder().err().expect("unsupported layout");
        assert!(err.contains(if fused { "fused" } else { "RMSNorm" }), "{err}");
    }
}

#[test]
fn qwen_attention_settings_are_validated_before_the_first_token() {
    let f = Fixture::new();
    let config = json!({
        "model_type":"qwen3_next", "num_hidden_layers":2, "vocab_size":2,
        "hidden_size":16, "layer_types":["linear_attention", "full_attention"],
        "linear_num_key_heads":1, "linear_num_value_heads":1,
        "linear_key_head_dim":1, "linear_value_head_dim":1, "linear_conv_kernel_dim":2,
        "num_attention_heads":2, "num_key_value_heads":1
    });
    // Enough to construct the decoder and identify its norm convention, but no
    // projections: invalid settings must fail before attempting any token work.
    f.shard("model.safetensors", json!({
        "model.embed_tokens.weight":{"dtype":"F32","shape":[2,16],"data_offsets":[0,128]},
        "model.layers.0.linear_attn.conv1d.weight":{"dtype":"F32","shape":[3,2,1],"data_offsets":[128,152]}
    }), &[0;152]);
    f.json("config.json", config.clone());
    let c = f.open().unwrap();
    assert!(c.decoder().is_ok(), "valid omitted defaults and inferred head_dim");
    assert_eq!(c.metal_waits(), 0);
    drop(c);
    for (field, value, expected) in [
        ("linear_key_head_dim", json!(0), "linear_key_head_dim"),
        ("linear_num_key_heads", json!(2), "multiple of key head count"),
        ("linear_conv_kernel_dim", json!(0), "linear_conv_kernel_dim"),
        ("linear_value_head_dim", json!(1 << 27), "oversized recurrent state"),
        ("output_gate_type", json!("relu"), "unsupported linear attention gate"),
        ("output_gate_type", json!(false), "output_gate_type"),
        ("rms_norm_eps", json!(-1), "rms_norm_eps"),
        ("rms_norm_eps", json!("1e-6"), "rms_norm_eps"),
        ("attn_output_gate", json!("false"), "attn_output_gate"),
        ("attention_bias", json!(1), "attention_bias"),
        ("hidden_size", json!(17), "invalid GQA dimensions"),
        ("num_attention_heads", json!(0), "num_attention_heads"),
        ("num_key_value_heads", json!(3), "invalid GQA dimensions"),
        ("head_dim", json!(0), "head_dim"),
        ("rope_theta", json!(0), "invalid rotary dimensions"),
        ("rope_parameters", json!({"rope_theta":"10000"}), "rope_theta"),
        ("rope_scaling", json!([1, 2]), "RoPE"),
        ("partial_rotary_factor", json!(0.125), "invalid rotary dimensions"),
        ("rope_parameters", json!({"rope_type":"yarn"}), "unsupported RoPE type"),
    ] {
        let mut bad = config.clone();
        bad[field] = value;
        f.json("config.json", bad);
        let c = f.open().unwrap();
        let err = c.decoder().err().unwrap_or_else(|| panic!("accepted invalid {field} before decoding"));
        assert!(err.contains(expected), "{field}: {err}");
        assert_eq!(c.metal_waits(), 0);
    }
}

#[test]
fn malformed_mode_and_context_are_not_silently_defaulted() {
    let f = Fixture::new();
    f.shards();
    f.json("config.json", json!({"quantization":{"bits":3,"group_size":32,"mode":9}}));
    assert!(f.open().unwrap().row("emb",0).is_err());
    for bad in [json!(-1), json!(0), json!(1.5), json!("2048")] {
        f.json("config.json", json!({"model_type":"qwen3_next","max_position_embeddings":bad,"vocab_size":2}));
        let c = f.open().unwrap();
        assert!(c.decoder().err().unwrap().contains("max_position_embeddings"));
    }
}

#[test]
fn rejects_affine_embedding_overflow() {
    let f = Fixture::new();
    let mut data = vec![255;16];
    data.extend(f32::MAX.to_le_bytes());
    data.extend(0.0_f32.to_le_bytes());
    f.shard("model.safetensors", json!({
        "x.weight":{"dtype":"U32","shape":[1,4],"data_offsets":[0,16]},
        "x.scales":{"dtype":"F32","shape":[1,1],"data_offsets":[16,20]},
        "x.biases":{"dtype":"F32","shape":[1,1],"data_offsets":[20,24]}
    }), &data);
    let c = f.open().unwrap();
    assert!(c.row("x", 0).unwrap_err().contains("non-finite"));
}

#[test]
fn resolves_unprefixed_per_layer_quantization_overrides_for_vlm_checkpoints() {
    // Reproduces Unsloth VLM MLX checkpoints where SafeTensors tensors use
    // `language_model.model.*` while `config.json` quantization overrides omit
    // the `language_model.` prefix and assign mixed bits (e.g. 8-bit attention, 5-bit down_proj).
    let f = Fixture::new();
    f.json("config.json", json!({
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "model.layers.0.linear_attn.in_proj_qkv": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine"
            },
            "model.layers.0.mlp.switch_mlp.down_proj": {
                "bits": 5,
                "group_size": 64
            }
        }
    }));
    // Width = 64 -> 1 group of 64.
    // 8-bit packed into U32: 64 * 8 / 32 = 16 U32s (64 bytes), scales/biases [1, 1] F32.
    // 5-bit packed into U32: 64 * 5 / 32 = 10 U32s (40 bytes), scales/biases [1, 1] F32.
    let mut data = Vec::new();
    let q8_w_start = data.len();
    data.extend(0u8..64u8); // 16 U32s = 64 bytes
    let q8_s_start = data.len();
    data.extend(1.0_f32.to_le_bytes());
    let q8_b_start = data.len();
    data.extend(0.0_f32.to_le_bytes());
    let q5_w_start = data.len();
    data.extend(vec![0u8; 40]); // 10 U32s = 40 bytes
    let q5_s_start = data.len();
    data.extend(1.0_f32.to_le_bytes());
    let q5_b_start = data.len();
    data.extend(2.0_f32.to_le_bytes());
    f.shard("model.safetensors", json!({
        "language_model.model.layers.0.linear_attn.in_proj_qkv.weight": {
            "dtype": "U32", "shape": [1, 16], "data_offsets": [q8_w_start, q8_s_start]
        },
        "language_model.model.layers.0.linear_attn.in_proj_qkv.scales": {
            "dtype": "F32", "shape": [1, 1], "data_offsets": [q8_s_start, q8_b_start]
        },
        "language_model.model.layers.0.linear_attn.in_proj_qkv.biases": {
            "dtype": "F32", "shape": [1, 1], "data_offsets": [q8_b_start, q5_w_start]
        },
        "language_model.model.layers.0.mlp.switch_mlp.down_proj.weight": {
            "dtype": "U32", "shape": [1, 10], "data_offsets": [q5_w_start, q5_s_start]
        },
        "language_model.model.layers.0.mlp.switch_mlp.down_proj.scales": {
            "dtype": "F32", "shape": [1, 1], "data_offsets": [q5_s_start, q5_b_start]
        },
        "language_model.model.layers.0.mlp.switch_mlp.down_proj.biases": {
            "dtype": "F32", "shape": [1, 1], "data_offsets": [q5_b_start, data.len()]
        }
    }), &data);
    let c = f.open().unwrap();
    let row8 = c.row("language_model.model.layers.0.linear_attn.in_proj_qkv", 0).unwrap();
    assert_eq!(row8.len(), 64);
    assert_eq!(row8[0], 0.0);
    assert_eq!(row8[63], 63.0);
    let row5 = c.row("language_model.model.layers.0.mlp.switch_mlp.down_proj", 0).unwrap();
    assert_eq!(row5.len(), 64);
    assert!(row5.iter().all(|&v| (v - 2.0).abs() < 1e-6));
}

#[test]
fn opens_huggingface_cache_symlinked_shards() {
    use std::os::unix::fs::symlink;
    let blobs = Fixture::new();
    blobs.shard(
        "blob_deadbeef",
        json!({"w.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}),
        &[1.5_f32, -2.5].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>(),
    );
    let snap = Fixture::new();
    snap.json("config.json", json!({}));
    symlink(blobs.0.join("blob_deadbeef"), snap.0.join("model.safetensors")).unwrap();
    let c = snap.open().unwrap();
    assert_eq!(c.row("w", 0).unwrap(), vec![1.5, -2.5]);

    // Symlink to a directory must still be rejected.
    let bad = Fixture::new();
    bad.json("config.json", json!({}));
    symlink(&blobs.0, bad.0.join("model.safetensors")).unwrap();
    assert!(bad.open().err().unwrap().contains("not a regular SafeTensors file"));
}

#[test]
fn mistral5_gpu_2bit_and_3bit_moe_match_host_oracle_across_decode_and_prefill() {
    for expert_bits in [2usize, 3usize] {
        let f = Fixture::new();
        let hidden = 512usize;
        let vocab = 8usize;
        let heads = 16usize;
        let dim = 256usize;
        let experts = 8usize;
        let top_k = 2usize;
        let latent = 256usize;
        let moe_inter = 512usize;
        let dense_inter = 512usize;

        let mut qcfg = serde_json::Map::new();
        qcfg.insert("bits".into(), json!(8));
        qcfg.insert("group_size".into(), json!(64));
        qcfg.insert("mode".into(), json!("affine"));
        for p in ["w1", "w2"] {
            qcfg.insert(
                format!("language_model.model.layers.0.mlp.switch_mlp.{p}"),
                json!({"bits": expert_bits, "group_size": 64, "mode": "affine"}),
            );
        }
        f.json("config.json", json!({
            "quantization": Value::Object(qcfg),
            "text_config": {
                "model_type": "mistral_large5",
                "hidden_size": hidden,
                "vocab_size": vocab,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "ffn_layer_types": ["moe"],
                "head_dim": dim,
                "v_head_dim": dim,
                "num_attention_heads": heads,
                "num_key_value_heads": 1,
                "tie_word_embeddings": false,
                "num_residual_streams": 3,
                "wide_residual_max_forget": 0.5,
                "rms_norm_eps": 1e-6,
                "index_topk": 128,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 64,
                "linear_num_householder": 3,
                "linear_conv_kernel_dim": 4,
                "scoring_func": "sigmoid",
                "router_bias_space": "score",
                "norm_topk_prob": true,
                "use_load_balancing_bias": true,
                "n_shared_experts": 1,
                "activation_tanh_clamp_scale": 16.0,
                "n_routed_experts": experts,
                "num_experts_per_tok": top_k,
                "moe_latent_size": latent,
                "moe_intermediate_size": moe_inter,
                "intermediate_size": dense_inter,
                "routed_scaling_factor": 1.25
            }
        }));

        struct Builder {
            header: serde_json::Map<String, Value>,
            bytes: Vec<u8>,
        }
        impl Builder {
            fn add_raw(&mut self, name: &str, dtype: &str, shape: &[usize], raw: &[u8]) {
                let start = self.bytes.len();
                self.bytes.extend_from_slice(raw);
                self.header.insert(
                    format!("language_model.{name}"),
                    json!({"dtype": dtype, "shape": shape, "data_offsets": [start, self.bytes.len()]}),
                );
            }
            fn add_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
                let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.add_raw(name, "F32", shape, &raw);
            }
            fn add_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
                let raw: Vec<u8> = vals
                    .iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                self.add_raw(name, "BF16", shape, &raw);
            }
            fn add_q8(&mut self, base: &str, rows: usize, cols: usize, seed: usize) {
                let groups = cols / 64;
                let codes: Vec<u8> = (0..rows * cols)
                    .map(|i| ((i.wrapping_mul(17 + seed) ^ (i / 31) ^ (seed * 29)) & 0xff) as u8)
                    .collect();
                let scales: Vec<u8> = (0..rows * groups)
                    .flat_map(|g| ((0x3900u16 + ((g + seed) % 7) as u16 * 8) as u16).to_le_bytes())
                    .collect();
                let biases: Vec<u8> = (0..rows * groups)
                    .flat_map(|g| ((0xbb00u16 + ((g + seed) % 5) as u16 * 8) as u16).to_le_bytes())
                    .collect();
                self.add_raw(&format!("{base}.weight"), "U32", &[rows, cols / 4], &codes);
                self.add_raw(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
                self.add_raw(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
            }
        }
        let mut b = Builder { header: serde_json::Map::new(), bytes: Vec::new() };

        let emb: Vec<f32> = (0..vocab * hidden)
            .map(|i| {
                let tok = i / hidden;
                let c = i % hidden;
                let sgn = if (tok * 5 + c) % 3 == 0 { -1.0 } else { 1.0 };
                sgn * (((tok * 13 + c * 7) % 11 + 1) as f32) * 0.05
            })
            .collect();
        b.add_f32("model.embed_tokens.weight", &[vocab, hidden], &emb);
        b.add_q8("lm_head", vocab, hidden, 1);
        b.add_f32("model.norm.weight", &[hidden], &vec![1.0; hidden]);
        b.add_f32("model.wide_residual_readout.read_logit", &[3], &[0.1, -0.2, 0.3]);

        let l = "model.layers.0";
        for r in ["attention", "ffn"] {
            for op in ["read", "write", "retention"] {
                b.add_f32(&format!("{l}.{r}_wide_residual.{op}_logit"), &[3], &[0.05, -0.1, 0.15]);
            }
        }
        b.add_f32(&format!("{l}.input_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l}.post_attention_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l}.mlp.shortcut_norm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l}.mlp.routed_expert_norm.weight"), &[latent], &vec![1.0; latent]);
        b.add_f32(&format!("{l}.mlp.shortcut_wide_residual.read_logit"), &[3], &[0.0, 0.2, -0.1]);

        b.add_q8(&format!("{l}.self_attn.qkv_proj"), (heads + 2) * dim, hidden, 2);
        b.add_q8(&format!("{l}.self_attn.o_proj"), hidden, heads * dim, 3);
        let gate_w: Vec<f32> = (0..experts * hidden)
            .map(|i| {
                let e = i / hidden;
                let c = i % hidden;
                ((((e * 37 + c * 11) % 19) as f32) - 9.0) * 0.01
            })
            .collect();
        b.add_bf16(&format!("{l}.mlp.gate.weight"), &[experts, hidden], &gate_w);
        b.add_f32(&format!("{l}.mlp.router_biases"), &[experts], &[0.02, -0.01, 0.03, -0.02, 0.01, 0.0, -0.03, 0.015]);
        b.add_q8(&format!("{l}.mlp.routed_expert_down_proj"), latent, hidden, 4);
        b.add_q8(&format!("{l}.mlp.routed_expert_up_proj"), hidden, latent, 5);
        b.add_q8(&format!("{l}.mlp.shared_experts.w1"), dense_inter, hidden, 6);
        b.add_q8(&format!("{l}.mlp.shared_experts.w2"), hidden, dense_inter, 7);

        // Stacked 2-bit or 3-bit g64 BF16 routed experts: w1 [E, moe_inter, latent], w2 [E, latent, moe_inter].
        for (pi, (name, rows, cols)) in [("w1", moe_inter, latent), ("w2", latent, moe_inter)].into_iter().enumerate() {
            let base = format!("{l}.mlp.switch_mlp.{name}");
            let row_words = (cols / 32) * expert_bits;
            let row_bytes = row_words * 4;
            let groups = cols / 64;
            let mut codes = vec![0u8; experts * rows * row_bytes];
            for e in 0..experts {
                let seed = (e * 41 + pi * 19 + expert_bits * 7 + 5) as u8;
                for (j, byte) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                    *byte = seed.wrapping_add((j.wrapping_mul(13) ^ (j / 17)) as u8);
                }
            }
            let scales: Vec<u8> = (0..experts * rows * groups)
                .flat_map(|g| ((0x3a40u16 + ((g + pi * 3) % 7) as u16 * 8) as u16).to_le_bytes())
                .collect();
            let biases: Vec<u8> = (0..experts * rows * groups)
                .flat_map(|g| ((0xbc00u16 + ((g + pi * 5) % 5) as u16 * 8) as u16).to_le_bytes())
                .collect();
            b.add_raw(&format!("{base}.weight"), "U32", &[experts, rows, row_words], &codes);
            b.add_raw(&format!("{base}.scales"), "BF16", &[experts, rows, groups], &scales);
            b.add_raw(&format!("{base}.biases"), "BF16", &[experts, rows, groups], &biases);
        }

        f.shard("model.safetensors", Value::Object(b.header), &b.bytes);

        let prompt: Vec<u32> = (0..36).map(|i| ((i * 3 + i / 5) % vocab) as u32).collect();

        // 1) Independent pure host CPU oracle (shared_cache = 0 -> Engine::Cpu).
        let cpu_ckpt = f.open().unwrap();
        let mut cpu_dec = cpu_ckpt.decoder().unwrap();
        let mut oracle_logits = Vec::new();
        for &tok in &prompt {
            oracle_logits = cpu_dec.step(tok).unwrap();
        }
        let oracle_step1 = cpu_dec.step(inferrax::greedy_token(&oracle_logits).unwrap()).unwrap();

        // 2) GPU-resident single-token decode (m5_moe_w1_act{_u2} + m5_moe_w2_combine{_u2}).
        let mut gpu_ckpt = f.open().unwrap();
        gpu_ckpt.set_shared_cache_bytes(128 << 20);
        gpu_ckpt.set_expert_cache_bytes(128 << 20).unwrap();
        gpu_ckpt.preflight_expert_slab().unwrap();
        let mut dec1 = gpu_ckpt.decoder().unwrap();
        let mut gpu_logits = Vec::new();
        for &tok in &prompt {
            gpu_logits = dec1.step(tok).unwrap();
        }
        let err1 = gpu_logits.iter().zip(&oracle_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err1 < 1e-2, "Mistral 5 {expert_bits}-bit GPU single-token decode mismatch: err={err1}");
        let gpu_step1 = dec1.step(inferrax::greedy_token(&gpu_logits).unwrap()).unwrap();
        let err_s1 = gpu_step1.iter().zip(&oracle_step1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_s1 < 1e-2, "Mistral 5 {expert_bits}-bit GPU step+1 mismatch: err={err_s1}");

        // 3) GPU-resident grouped chunk decode (span=4 -> m5_moe_w1_act_grp{_u2} + m5_moe_w2_grp{_u2}).
        let mut dec4 = gpu_ckpt.decoder().unwrap();
        let mut grp_logits = Vec::new();
        for chunk in prompt.chunks(4) {
            let (&last, prefix) = chunk.split_last().unwrap();
            if !prefix.is_empty() {
                dec4.advance(prefix).unwrap();
            }
            grp_logits = dec4.step(last).unwrap();
        }
        let err4 = grp_logits.iter().zip(&oracle_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err4 < 1e-2, "Mistral 5 {expert_bits}-bit GPU grouped decode mismatch: err={err4}");

        // 4) GPU-resident batched prefill (P=36 -> m5_prefill_moe_w1{_u2}_nax* + w2) + decode continuation.
        let mut dec_pf = gpu_ckpt.decoder().unwrap();
        dec_pf.advance(&prompt[..35]).unwrap();
        let pf_logits = dec_pf.step(prompt[35]).unwrap();
        let err_pf = pf_logits.iter().zip(&oracle_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_pf < 2e-2, "Mistral 5 {expert_bits}-bit GPU batched prefill mismatch: err={err_pf}");
        let pf_step1 = dec_pf.step(inferrax::greedy_token(&pf_logits).unwrap()).unwrap();
        let err_pfs1 = pf_step1.iter().zip(&oracle_step1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_pfs1 < 2e-2, "Mistral 5 {expert_bits}-bit GPU prefill continuation mismatch: err={err_pfs1}");
    }
}

struct M5TestSpec {
    hidden: usize,
    vocab: usize,
    heads: usize,
    layer_types: &'static [&'static str],
    ffn_layer_types: &'static [&'static str],
    router_bias_space: &'static str,
    decay_lower_bound: Option<f32>,
    dt_bias_val: f32,
    router_biases: [f32; 8],
    expert_mode: M5ExpertMode,
    include_mtp_no_shortcut: bool,
}

#[derive(Clone, Copy)]
enum M5ExpertMode {
    Affine3,
    Mxfp4,
    F32DequantMxfp4,
}

fn decode_fp4_e2m1(nibble: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nibble & 15) as usize]
}

fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 { 5.87747175e-39 } else { f32::from_bits((e as u32) << 23) }
}

fn build_m5_fixture(spec: &M5TestSpec) -> Fixture {
    let f = Fixture::new();
    let hidden = spec.hidden;
    let vocab = spec.vocab;
    let heads = spec.heads;
    let dim = 256usize;
    let experts = 8usize;
    let top_k = 2usize;
    let latent = 256usize;
    let moe_inter = 512usize;
    let dense_inter = 512usize;
    let linear_heads = 2usize;
    let dk = 128usize;
    let dv = 64usize;
    let steps = 3usize;
    let kernel = 4usize;

    let mut qcfg = serde_json::Map::new();
    qcfg.insert("bits".into(), json!(8));
    qcfg.insert("group_size".into(), json!(64));
    qcfg.insert("mode".into(), json!("affine"));
    for (li, &ffn) in spec.ffn_layer_types.iter().enumerate() {
        if ffn == "moe" {
            let entry = match spec.expert_mode {
                M5ExpertMode::Affine3 => Some(json!({"bits": 3, "group_size": 64, "mode": "affine"})),
                M5ExpertMode::Mxfp4 => Some(json!({"bits": 4, "group_size": 32, "mode": "mxfp4"})),
                M5ExpertMode::F32DequantMxfp4 => None,
            };
            if let Some(v) = entry {
                for p in ["w1", "w2"] {
                    qcfg.insert(format!("language_model.model.layers.{li}.mlp.switch_mlp.{p}"), v.clone());
                }
            }
        }
    }
    if spec.include_mtp_no_shortcut {
        for p in ["w1", "w2"] {
            qcfg.insert(
                format!("language_model.mtp.layers.0.mlp.switch_mlp.{p}"),
                json!({"bits": 4, "group_size": 32, "mode": "mxfp4"}),
            );
        }
    }

    let mut text_cfg = json!({
        "model_type": "mistral_large5",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "num_hidden_layers": spec.layer_types.len(),
        "layer_types": spec.layer_types,
        "ffn_layer_types": spec.ffn_layer_types,
        "head_dim": dim,
        "v_head_dim": dim,
        "num_attention_heads": heads,
        "num_key_value_heads": 1,
        "tie_word_embeddings": false,
        "num_residual_streams": 3,
        "wide_residual_max_forget": 0.5,
        "rms_norm_eps": 1e-6,
        "index_topk": 128,
        "linear_num_key_heads": linear_heads,
        "linear_num_value_heads": linear_heads,
        "linear_key_head_dim": dk,
        "linear_value_head_dim": dv,
        "linear_num_householder": steps,
        "linear_conv_kernel_dim": kernel,
        "scoring_func": "sigmoid",
        "router_bias_space": spec.router_bias_space,
        "norm_topk_prob": true,
        "use_load_balancing_bias": true,
        "n_shared_experts": 1,
        "activation_tanh_clamp_scale": 16.0,
        "n_routed_experts": experts,
        "num_experts_per_tok": top_k,
        "moe_latent_size": latent,
        "moe_intermediate_size": moe_inter,
        "intermediate_size": dense_inter,
        "routed_scaling_factor": 1.25
    });
    if let Some(lb) = spec.decay_lower_bound {
        text_cfg["linear_decay_lower_bound"] = json!(lb);
    }
    f.json("config.json", json!({
        "quantization": Value::Object(qcfg),
        "text_config": text_cfg,
    }));

    struct Builder {
        header: serde_json::Map<String, Value>,
        bytes: Vec<u8>,
    }
    impl Builder {
        fn add_raw(&mut self, name: &str, dtype: &str, shape: &[usize], raw: &[u8]) {
            let start = self.bytes.len();
            self.bytes.extend_from_slice(raw);
            self.header.insert(
                format!("language_model.{name}"),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, self.bytes.len()]}),
            );
        }
        fn add_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.add_raw(name, "F32", shape, &raw);
        }
        fn add_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) {
            let raw: Vec<u8> = vals
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            self.add_raw(name, "BF16", shape, &raw);
        }
        fn add_q8(&mut self, base: &str, rows: usize, cols: usize, seed: usize) {
            let groups = cols / 64;
            let codes: Vec<u8> = (0..rows * cols)
                .map(|i| ((i.wrapping_mul(17 + seed) ^ (i / 31) ^ (seed * 29)) & 0xff) as u8)
                .collect();
            let scales: Vec<u8> = (0..rows * groups)
                .flat_map(|g| ((0x3900u16 + ((g + seed) % 7) as u16 * 8) as u16).to_le_bytes())
                .collect();
            let biases: Vec<u8> = (0..rows * groups)
                .flat_map(|g| ((0xbb00u16 + ((g + seed) % 5) as u16 * 8) as u16).to_le_bytes())
                .collect();
            self.add_raw(&format!("{base}.weight"), "U32", &[rows, cols / 4], &codes);
            self.add_raw(&format!("{base}.scales"), "BF16", &[rows, groups], &scales);
            self.add_raw(&format!("{base}.biases"), "BF16", &[rows, groups], &biases);
        }
        fn add_mxfp4_or_f32(&mut self, base: &str, experts: usize, rows: usize, cols: usize, seed: usize, f32_dequant: bool) {
            let row_words = cols / 8;
            let row_bytes = row_words * 4;
            let groups = cols / 32;
            let mut codes = vec![0u8; experts * rows * row_bytes];
            for e in 0..experts {
                let s = (e * 37 + seed * 19 + 5) as u8;
                for (j, byte) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                    *byte = s.wrapping_add((j.wrapping_mul(13) ^ (j / 11)) as u8);
                }
            }
            // UE8M0 exponents around 2^-6 .. 2^-4 (small finite weights matching BF16/FP16 range).
            let scales: Vec<u8> = (0..experts * rows * groups)
                .map(|g| 121u8 + ((g + seed * 3) % 3) as u8)
                .collect();
            if f32_dequant {
                let mut vals = vec![0.0f32; experts * rows * cols];
                for e in 0..experts {
                    for r in 0..rows {
                        for c in 0..cols {
                            let byte = codes[(e * rows + r) * row_bytes + (c / 2)];
                            let nib = if (c & 1) == 0 { byte & 15 } else { (byte >> 4) & 15 };
                            let sc = ue8m0_to_f32(scales[(e * rows + r) * groups + (c / 32)]);
                            vals[(e * rows + r) * cols + c] = decode_fp4_e2m1(nib) * sc;
                        }
                    }
                }
                self.add_f32(&format!("{base}.weight"), &[experts, rows, cols], &vals);
            } else {
                self.add_raw(&format!("{base}.weight"), "U32", &[experts, rows, row_words], &codes);
                self.add_raw(&format!("{base}.scales"), "U8", &[experts, rows, groups], &scales);
            }
        }
        fn add_affine3(&mut self, base: &str, experts: usize, rows: usize, cols: usize, seed: usize) {
            let row_words = (cols / 32) * 3;
            let row_bytes = row_words * 4;
            let groups = cols / 64;
            let mut codes = vec![0u8; experts * rows * row_bytes];
            for e in 0..experts {
                let s = (e * 41 + seed * 19 + 26) as u8;
                for (j, byte) in codes[e * rows * row_bytes..(e + 1) * rows * row_bytes].iter_mut().enumerate() {
                    *byte = s.wrapping_add((j.wrapping_mul(13) ^ (j / 17)) as u8);
                }
            }
            let scales: Vec<u8> = (0..experts * rows * groups)
                .flat_map(|g| ((0x3a40u16 + ((g + seed * 3) % 7) as u16 * 8) as u16).to_le_bytes())
                .collect();
            let biases: Vec<u8> = (0..experts * rows * groups)
                .flat_map(|g| ((0xbc00u16 + ((g + seed * 5) % 5) as u16 * 8) as u16).to_le_bytes())
                .collect();
            self.add_raw(&format!("{base}.weight"), "U32", &[experts, rows, row_words], &codes);
            self.add_raw(&format!("{base}.scales"), "BF16", &[experts, rows, groups], &scales);
            self.add_raw(&format!("{base}.biases"), "BF16", &[experts, rows, groups], &biases);
        }
    }

    let mut b = Builder { header: serde_json::Map::new(), bytes: Vec::new() };
    let emb: Vec<f32> = (0..vocab * hidden)
        .map(|i| {
            let tok = i / hidden;
            let c = i % hidden;
            let sgn = if (tok * 5 + c) % 3 == 0 { -1.0 } else { 1.0 };
            sgn * (((tok * 13 + c * 7) % 11 + 1) as f32) * 0.05
        })
        .collect();
    b.add_f32("model.embed_tokens.weight", &[vocab, hidden], &emb);
    b.add_q8("lm_head", vocab, hidden, 1);
    b.add_f32("model.norm.weight", &[hidden], &vec![1.0; hidden]);
    b.add_f32("model.wide_residual_readout.read_logit", &[3], &[0.1, -0.2, 0.3]);

    for (li, (&attn_kind, &ffn_kind)) in spec.layer_types.iter().zip(spec.ffn_layer_types).enumerate() {
        let l = format!("model.layers.{li}");
        for r in ["attention", "ffn"] {
            for op in ["read", "write", "retention"] {
                b.add_f32(&format!("{l}.{r}_wide_residual.{op}_logit"), &[3], &[0.05, -0.1, 0.15]);
            }
        }
        b.add_f32(&format!("{l}.input_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l}.post_attention_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        if attn_kind == "linear_attention" {
            let channels = linear_heads * (dk + steps * (dk + dv));
            let gate_out = linear_heads * dv;
            b.add_q8(&format!("{l}.self_attn.wqkv_gate"), channels + gate_out, hidden, 10 + li);
            let beta_w: Vec<f32> = (0..linear_heads * (1 + steps) * hidden)
                .map(|i| (((i * 19 + li * 7) % 13) as f32 - 6.0) * 0.01)
                .collect();
            b.add_bf16(&format!("{l}.self_attn.w_decay_beta.weight"), &[linear_heads * (1 + steps), hidden], &beta_w);
            let conv: Vec<f32> = (0..channels * kernel)
                .map(|i| (((i * 11 + 3) % 9) as f32 - 4.0) * 0.05)
                .collect();
            b.add_f32(&format!("{l}.self_attn.conv1d.weight"), &[channels, kernel, 1], &conv);
            b.add_f32(&format!("{l}.self_attn.A_log"), &[linear_heads], &vec![0.5; linear_heads]);
            b.add_f32(&format!("{l}.self_attn.dt_bias"), &[linear_heads], &vec![spec.dt_bias_val; linear_heads]);
            b.add_f32(&format!("{l}.self_attn.o_norm.weight"), &[gate_out], &vec![1.0; gate_out]);
            b.add_q8(&format!("{l}.self_attn.o_proj"), hidden, gate_out, 20 + li);
        } else {
            b.add_q8(&format!("{l}.self_attn.qkv_proj"), (heads + 2) * dim, hidden, 2 + li);
            b.add_q8(&format!("{l}.self_attn.o_proj"), hidden, heads * dim, 3 + li);
        }
        if ffn_kind == "dense" {
            b.add_q8(&format!("{l}.mlp.w1"), dense_inter, hidden, 6 + li);
            b.add_q8(&format!("{l}.mlp.w2"), hidden, dense_inter, 7 + li);
        } else if ffn_kind == "moe" {
            b.add_f32(&format!("{l}.mlp.shortcut_norm.weight"), &[hidden], &vec![1.0; hidden]);
            b.add_f32(&format!("{l}.mlp.routed_expert_norm.weight"), &[latent], &vec![1.0; latent]);
            b.add_f32(&format!("{l}.mlp.shortcut_wide_residual.read_logit"), &[3], &[0.0, 0.2, -0.1]);
            let gate_w: Vec<f32> = (0..experts * hidden)
                .map(|i| {
                    let e = i / hidden;
                    let c = i % hidden;
                    ((((e * 37 + c * 11) % 19) as f32) - 9.0) * 0.01
                })
                .collect();
            b.add_bf16(&format!("{l}.mlp.gate.weight"), &[experts, hidden], &gate_w);
            b.add_f32(&format!("{l}.mlp.router_biases"), &[experts], &spec.router_biases);
            b.add_q8(&format!("{l}.mlp.routed_expert_down_proj"), latent, hidden, 4 + li);
            b.add_q8(&format!("{l}.mlp.routed_expert_up_proj"), hidden, latent, 5 + li);
            b.add_q8(&format!("{l}.mlp.shared_experts.w1"), dense_inter, hidden, 6 + li);
            b.add_q8(&format!("{l}.mlp.shared_experts.w2"), hidden, dense_inter, 7 + li);
            for (pi, (name, rows, cols)) in [("w1", moe_inter, latent), ("w2", latent, moe_inter)].into_iter().enumerate() {
                let base = format!("{l}.mlp.switch_mlp.{name}");
                match spec.expert_mode {
                    M5ExpertMode::Affine3 => b.add_affine3(&base, experts, rows, cols, pi + li),
                    M5ExpertMode::Mxfp4 => b.add_mxfp4_or_f32(&base, experts, rows, cols, pi + li, false),
                    M5ExpertMode::F32DequantMxfp4 => b.add_mxfp4_or_f32(&base, experts, rows, cols, pi + li, true),
                }
            }
        }
    }

    if spec.include_mtp_no_shortcut {
        let mtp = "mtp";
        let l0 = "mtp.layers.0";
        b.add_f32(&format!("{mtp}.norm_e.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{mtp}.norm_h.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{mtp}.norm.weight"), &[hidden], &vec![1.0; hidden]);
        let eagle_w: Vec<f32> = (0..hidden * (2 * hidden))
            .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.005)
            .collect();
        b.add_bf16(&format!("{mtp}.eagle_linear.weight"), &[hidden, 2 * hidden], &eagle_w);
        // Intentionally omit `mtp.layers.0.mlp.shortcut_norm.weight` to exercise the non-shortcut path!
        b.add_f32(&format!("{l0}.input_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l0}.post_attention_layernorm.weight"), &[hidden], &vec![1.0; hidden]);
        b.add_f32(&format!("{l0}.mlp.routed_expert_norm.weight"), &[latent], &vec![1.0; latent]);
        b.add_q8(&format!("{l0}.self_attn.qkv_proj"), (heads + 2) * dim, hidden, 30);
        b.add_q8(&format!("{l0}.self_attn.o_proj"), hidden, heads * dim, 31);
        let gate_w: Vec<f32> = (0..experts * hidden)
            .map(|i| (((i * 23 + 3) % 19) as f32 - 9.0) * 0.01)
            .collect();
        b.add_bf16(&format!("{l0}.mlp.gate.weight"), &[experts, hidden], &gate_w);
        b.add_f32(&format!("{l0}.mlp.router_biases"), &[experts], &spec.router_biases);
        b.add_q8(&format!("{l0}.mlp.routed_expert_down_proj"), latent, hidden, 32);
        b.add_q8(&format!("{l0}.mlp.routed_expert_up_proj"), hidden, latent, 33);
        b.add_q8(&format!("{l0}.mlp.shared_experts.w1"), dense_inter, hidden, 34);
        b.add_q8(&format!("{l0}.mlp.shared_experts.w2"), hidden, dense_inter, 35);
        b.add_mxfp4_or_f32(&format!("{l0}.mlp.switch_mlp.w1"), experts, moe_inter, latent, 40, false);
        b.add_mxfp4_or_f32(&format!("{l0}.mlp.switch_mlp.w2"), experts, latent, moe_inter, 41, false);
    }

    f.shard("model.safetensors", Value::Object(b.header), &b.bytes);
    f
}

fn assert_m5_gpu_matches_oracle(gpu_f: &Fixture, oracle_f: &Fixture, vocab: usize, label: &str) {
    let prompt: Vec<u32> = (0..36).map(|i| ((i * 3 + i / 5) % vocab) as u32).collect();

    let cpu_ckpt = oracle_f.open().unwrap();
    let mut cpu_dec = cpu_ckpt.decoder().unwrap();
    let mut oracle_logits = Vec::new();
    for &tok in &prompt {
        oracle_logits = cpu_dec.step(tok).unwrap();
    }
    let oracle_step1 = cpu_dec.step(inferrax::greedy_token(&oracle_logits).unwrap()).unwrap();

    let mut gpu_ckpt = gpu_f.open().unwrap();
    gpu_ckpt.set_shared_cache_bytes(256 << 20);
    gpu_ckpt.set_expert_cache_bytes(128 << 20).unwrap();
    gpu_ckpt.preflight_expert_slab().unwrap();

    let mut dec1 = gpu_ckpt.decoder().unwrap();
    let mut gpu_logits = Vec::new();
    for &tok in &prompt {
        gpu_logits = dec1.step(tok).unwrap();
    }
    let err1 = gpu_logits.iter().zip(&oracle_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err1 < 1e-2, "{label}: single-token decode mismatch err={err1}");
    let gpu_step1 = dec1.step(inferrax::greedy_token(&gpu_logits).unwrap()).unwrap();
    let err_s1 = gpu_step1.iter().zip(&oracle_step1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err_s1 < 1e-2, "{label}: step+1 mismatch err={err_s1}");

    let mut dec4 = gpu_ckpt.decoder().unwrap();
    let mut grp_logits = Vec::new();
    for chunk in prompt.chunks(4) {
        let (&last, prefix) = chunk.split_last().unwrap();
        if !prefix.is_empty() {
            dec4.advance(prefix).unwrap();
        }
        grp_logits = dec4.step(last).unwrap();
    }
    let err4 = grp_logits.iter().zip(&oracle_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err4 < 1e-2, "{label}: grouped decode mismatch err={err4}");

    let mut dec_pf = gpu_ckpt.decoder().unwrap();
    dec_pf.advance(&prompt[..35]).unwrap();
    let pf_logits = dec_pf.step(prompt[35]).unwrap();
    let err_pf = pf_logits.iter().zip(&oracle_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err_pf < 2e-2, "{label}: batched prefill mismatch err={err_pf}");
    let pf_step1 = dec_pf.step(inferrax::greedy_token(&pf_logits).unwrap()).unwrap();
    let err_pfs1 = pf_step1.iter().zip(&oracle_step1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err_pfs1 < 2e-2, "{label}: prefill continuation mismatch err={err_pfs1}");
}

#[test]
fn mistral5_gpu_wide_hidden_and_8_heads_match_host_oracle() {
    // hidden=3584 (>3072 -> exercises vals[6] norms and %512 Q2 alignment), heads=8 (!=16 -> 8-head NAX MQA).
    let f = build_m5_fixture(&M5TestSpec {
        hidden: 3584,
        vocab: 8,
        heads: 8,
        layer_types: &["full_attention"],
        ffn_layer_types: &["moe"],
        router_bias_space: "score",
        decay_lower_bound: None,
        dt_bias_val: 0.0,
        router_biases: [0.02, -0.01, 0.03, -0.02, 0.01, 0.0, -0.03, 0.015],
        expert_mode: M5ExpertMode::Affine3,
        include_mtp_no_shortcut: false,
    });
    assert_m5_gpu_matches_oracle(&f, &f, 8, "wide-hidden-3584-heads-8");
}

#[test]
fn mistral5_gpu_logit_router_bias_and_decay_lower_bound_match_host_oracle() {
    // dt_bias=50.0 forces linear_decay_lower_bound=-1.5 to actively clamp GDP decay;
    // large router_biases make logit-space selection diverge from score-space selection.
    let f = build_m5_fixture(&M5TestSpec {
        hidden: 512,
        vocab: 8,
        heads: 8,
        layer_types: &["linear_attention", "full_attention"],
        ffn_layer_types: &["dense", "moe"],
        router_bias_space: "logit",
        decay_lower_bound: Some(-1.5),
        dt_bias_val: 50.0,
        router_biases: [-2.0, 2.5, -1.5, 0.8, 1.9, -0.5, 0.4, -1.0],
        expert_mode: M5ExpertMode::Affine3,
        include_mtp_no_shortcut: false,
    });
    assert_m5_gpu_matches_oracle(&f, &f, 8, "logit-bias-and-decay-bound");
}

#[test]
fn mistral5_gpu_mxfp4_moe_matches_dequantized_host_oracle_across_decode_and_prefill() {
    let base = M5TestSpec {
        hidden: 512,
        vocab: 8,
        heads: 8,
        layer_types: &["full_attention"],
        ffn_layer_types: &["moe"],
        router_bias_space: "logit",
        decay_lower_bound: None,
        dt_bias_val: 0.0,
        router_biases: [0.1, -0.2, 0.3, -0.1, 0.2, 0.0, -0.3, 0.15],
        expert_mode: M5ExpertMode::Mxfp4,
        include_mtp_no_shortcut: false,
    };
    let oracle_spec = M5TestSpec { expert_mode: M5ExpertMode::F32DequantMxfp4, ..base };
    let gpu_f = build_m5_fixture(&base);
    let oracle_f = build_m5_fixture(&oracle_spec);
    assert_m5_gpu_matches_oracle(&gpu_f, &oracle_f, 8, "mxfp4-moe");
}

#[test]
fn mistral5_gpu_mtp_without_shortcut_norm_drafts_and_matches_greedy() {
    use inferrax::scheduler::Scheduler;

    let f = build_m5_fixture(&M5TestSpec {
        hidden: 512,
        vocab: 128,
        heads: 8,
        layer_types: &["full_attention"],
        ffn_layer_types: &["moe"],
        router_bias_space: "logit",
        decay_lower_bound: None,
        dt_bias_val: 0.0,
        router_biases: [0.1, -0.2, 0.3, -0.1, 0.2, 0.0, -0.3, 0.15],
        expert_mode: M5ExpertMode::Mxfp4,
        include_mtp_no_shortcut: true,
    });
    let mut gpu_ckpt = f.open().unwrap();
    gpu_ckpt.set_shared_cache_bytes(256 << 20);
    gpu_ckpt.set_expert_cache_bytes(128 << 20).unwrap();
    gpu_ckpt.preflight_expert_slab().unwrap();
    assert!(gpu_ckpt.has_mistral5_mtp());

    let prompt: Vec<u32> = (0..12).map(|i| (i * 7) % 128).collect();
    let max_new = 8usize;

    // Reference non-speculative greedy sequence on GPU.
    let mut ref_dec = gpu_ckpt.decoder().unwrap();
    ref_dec.advance(&prompt[..prompt.len() - 1]).unwrap();
    let mut logits = ref_dec.step(*prompt.last().unwrap()).unwrap();
    let mut expected = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let tok = inferrax::greedy_token(&logits).unwrap();
        expected.push(tok);
        if expected.len() < max_new {
            logits = ref_dec.step(tok).unwrap();
        }
    }

    // Speculative Scheduler with built-in MTP (no shortcut_norm in MTP block).
    let mut sched = Scheduler::with_lookahead(&gpu_ckpt, 1, 256, 3).unwrap();
    sched.submit("mtp-no-shortcut", prompt, max_new).unwrap();
    let mut got = Vec::new();
    while !sched.is_empty() {
        for ev in sched.tick().unwrap() {
            if let Some(error) = ev.error {
                panic!("unexpected scheduler error: {error}");
            }
            if let Some(token) = ev.token {
                got.push(token);
            }
        }
    }
    assert_eq!(got, expected, "MTP without shortcut_norm diverged from greedy decoder");
    assert!(
        sched.draft_stats().verified > 0,
        "expected built-in MTP without shortcut_norm to propose and verify draft tokens"
    );
}
