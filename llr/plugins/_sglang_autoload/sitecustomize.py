"""Zero-patch autoload shim for spawned SGLang Scheduler / TP worker subprocesses.

Only activates when ``SGLANG_LLR_ENABLE=1`` (set automatically by ``llr-sglang-serve``
or ``llr.plugins.sglang_plugin.enable_sglang_llr_runtime()``).
"""

import os

if os.environ.get("SGLANG_LLR_ENABLE", "0").strip().lower() in ("1", "true", "yes", "on"):
    try:
        from llr.plugins.sglang_plugin import install_sglang_llr_class_hooks

        install_sglang_llr_class_hooks()
    except Exception:
        pass
