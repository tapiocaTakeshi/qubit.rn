#include "models.h"

// Qubit AI NeuroQuantum (Qubit Fox and siblings)
//
// GPT-style decoder with learned absolute positions, a pre-norm local (sliding window)
// self-attention and a feed-forward sublayer that blends a standard GELU FFN with a
// QBNN (Quantum-Bit Neural Network) branch:
//
//   ffn(x) = (1 - blend) * W2 gelu(W1 x) + blend * QBNN2(QBNN1(x))
//
// One QBNN layer, with lambda_eff already folded into J by the converter:
//
//   s     = tanh(h)
//   h~    = W h + b
//   delta = (J s) * tanh(h~)
//   corr  = delta * min(rho * |h~| / (|delta| + 1e-6), 1)     (per token)
//   out   = gelu(LayerNorm(h~ + corr))
//
// The Bloch x/y terms of the reference implementation are zero for checkpoints that do not
// carry J_xy (they are filled with zeros on load), so they are not part of this graph.

void llama_model_neuroquantum::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
    ml.get_key(LLM_KV_QBNN_RHO,   qbnn_rho,   false);
    ml.get_key(LLM_KV_QBNN_BLEND, qbnn_blend, false);

    // LocalAttention: every layer sees at most the last `attention_window` keys
    // (a window of n_ctx_train is the same as full causal attention)
    hparams.n_swa = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0); // all layers use the window

    switch (hparams.n_layer()) {
        case 7: type = LLM_TYPE_70M; break; // Qubit Fox (73M)
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_neuroquantum::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    pos_embd = create_tensor(tn(LLM_TENSOR_POS_EMBD,   "weight"), {n_embd, n_ctx_train}, 0);

    output_norm   = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output_norm_b = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "bias"),   {n_embd}, 0);
    output        = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.attn_norm_b = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "bias",   i), {n_embd}, 0);

        layer.wq   = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd}, 0);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   i), {n_embd}, 0);
        layer.wk   = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, n_embd_gqa}, 0);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   i), {n_embd_gqa}, 0);
        layer.wv   = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, n_embd_gqa}, 0);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   i), {n_embd_gqa}, 0);
        layer.wo   = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
        layer.wo_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias",   i), {n_embd}, 0);

        layer.ffn_norm   = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_norm_b = create_tensor(tn(LLM_TENSOR_FFN_NORM, "bias",   i), {n_embd}, 0);

        layer.ffn_up     = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up_b   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "bias",   i), {n_ff}, 0);
        layer.ffn_down   = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_down_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias",   i), {n_embd}, 0);

        layer.qbnn_up        = create_tensor(tn(LLM_TENSOR_QBNN_UP,        "weight", i), {n_embd, n_ff}, 0);
        layer.qbnn_up_b      = create_tensor(tn(LLM_TENSOR_QBNN_UP,        "bias",   i), {n_ff}, 0);
        layer.qbnn_up_j      = create_tensor(tn(LLM_TENSOR_QBNN_UP_J,      "weight", i), {n_embd, n_ff}, 0);
        layer.qbnn_up_norm   = create_tensor(tn(LLM_TENSOR_QBNN_UP_NORM,   "weight", i), {n_ff}, 0);
        layer.qbnn_up_norm_b = create_tensor(tn(LLM_TENSOR_QBNN_UP_NORM,   "bias",   i), {n_ff}, 0);

        layer.qbnn_down        = create_tensor(tn(LLM_TENSOR_QBNN_DOWN,      "weight", i), {n_ff, n_embd}, 0);
        layer.qbnn_down_b      = create_tensor(tn(LLM_TENSOR_QBNN_DOWN,      "bias",   i), {n_embd}, 0);
        layer.qbnn_down_j      = create_tensor(tn(LLM_TENSOR_QBNN_DOWN_J,    "weight", i), {n_ff, n_embd}, 0);
        layer.qbnn_down_norm   = create_tensor(tn(LLM_TENSOR_QBNN_DOWN_NORM, "weight", i), {n_embd}, 0);
        layer.qbnn_down_norm_b = create_tensor(tn(LLM_TENSOR_QBNN_DOWN_NORM, "bias",   i), {n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_neuroquantum::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

ggml_tensor * llama_model_neuroquantum::graph::build_qbnn_layer(ggml_tensor * h_prev,
        ggml_tensor * w, ggml_tensor * b, ggml_tensor * j,
        ggml_tensor * norm, ggml_tensor * norm_b, float rho, int il) {
    ggml_tensor * s = ggml_tanh(ctx0, h_prev);

    ggml_tensor * h_tilde = build_lora_mm(w, h_prev);
    h_tilde = ggml_add(ctx0, h_tilde, b);
    cb(h_tilde, "qbnn_htilde", il);

    // entanglement correction: delta_j = (sum_i J_ij s_i) * tanh(h~_j)
    ggml_tensor * delta = build_lora_mm(j, s);
    delta = ggml_mul(ctx0, delta, ggml_tanh(ctx0, h_tilde));
    cb(delta, "qbnn_delta", il);

    // per-token clipping: |corr| <= rho * |h~|
    ggml_tensor * n_h = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h_tilde)));
    ggml_tensor * n_d = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, delta)));
    n_d = ggml_scale_bias(ctx0, n_d, 1.0f, 1e-6f);
    ggml_tensor * clip = ggml_div(ctx0, ggml_scale(ctx0, n_h, rho), n_d);
    clip = ggml_clamp(ctx0, clip, -INFINITY, 1.0f);
    delta = ggml_mul(ctx0, delta, clip);

    ggml_tensor * cur = ggml_add(ctx0, h_tilde, delta);
    cur = build_norm(cur, norm, norm_b, LLM_NORM, il);
    cur = ggml_gelu_erf(ctx0, cur);
    cb(cur, "qbnn_out", il);
    return cur;
}

llama_model_neuroquantum::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_neuroquantum &>(model);

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const float blend = m.qbnn_blend;
    const float rho   = m.qbnn_rho;

    ggml_tensor * cur;
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv_iswa();

    ggml_tensor * pos = ggml_get_rows(ctx0, model.pos_embd, inp_pos);
    cb(pos, "pos_embd", -1);

    inpL = ggml_add(ctx0, inpL, pos);
    cb(inpL, "inpL", -1);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        cur = build_norm(inpL, layer.attn_norm, layer.attn_norm_b, LLM_NORM, il);
        cb(cur, "attn_norm", il);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

            cur = build_attn(inp_attn,
                    layer.wo, layer.wo_b,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        ggml_tensor * x = build_norm(ffn_inp, layer.ffn_norm, layer.ffn_norm_b, LLM_NORM, il);
        cb(x, "ffn_norm", il);

        // standard FFN (exact erf GELU, as torch nn.GELU)
        ggml_tensor * ffn_std = build_lora_mm(layer.ffn_up, x);
        ffn_std = ggml_add(ctx0, ffn_std, layer.ffn_up_b);
        ffn_std = ggml_gelu_erf(ctx0, ffn_std);
        ffn_std = build_lora_mm(layer.ffn_down, ffn_std);
        ffn_std = ggml_add(ctx0, ffn_std, layer.ffn_down_b);
        cb(ffn_std, "ffn_std", il);

        // QBNN FFN
        ggml_tensor * ffn_q = build_qbnn_layer(x,
                layer.qbnn_up, layer.qbnn_up_b, layer.qbnn_up_j,
                layer.qbnn_up_norm, layer.qbnn_up_norm_b, rho, il);
        ffn_q = build_qbnn_layer(ffn_q,
                layer.qbnn_down, layer.qbnn_down_b, layer.qbnn_down_j,
                layer.qbnn_down_norm, layer.qbnn_down_norm_b, rho, il);
        cb(ffn_q, "ffn_qbnn", il);

        cur = ggml_add(ctx0, ggml_scale(ctx0, ffn_std, 1.0f - blend), ggml_scale(ctx0, ffn_q, blend));
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm, model.output_norm_b, LLM_NORM, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
