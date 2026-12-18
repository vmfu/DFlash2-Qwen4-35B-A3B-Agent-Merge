"""q4c_merge: training-free TIES merge of DFlash2 draft bodies for Qwen4-35B-A3B and the GGUF tools around it.

Modules: ``ties`` (TIES-Merging, numpy), ``convert`` (safetensors -> GGUF by template), ``ggufio`` (tensor directory of a
GGUF file), ``build_cards`` (quantization recipe for llama-quantize and the build manifest).
"""
__version__ = "1.0.0"
