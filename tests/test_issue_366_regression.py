"""Regression tests for GitHub issue #366.

These tests encode the *intended* behaviour and must FAIL before the fix is
applied, and PASS after.

Problem A – Zero-token fit must not silently become a 4 096-token success.
Problem B – Configured context must be respected; runtime and prompt-cache
            budget must agree on the effective context length; exceeding the
            memory-safe limit must be a hard error.
"""

from types import SimpleNamespace

import pytest

import mlx_engine.model_kit.batched_vision.model_kit as model_kit_module
from mlx_engine.model_kit.batched_vision.context_fit import (
    CacheFitProfile,
    ContextFitResult,
    calculate_context_fit,
)
from mlx_engine.model_kit.batched_vision import context_fit
from mlx_engine.model_kit.batched_vision.model_kit import BatchedVisionModelKit
from mlx_engine.model_kit.batched_vision.prompt_cache.cache_store import (
    VlmPromptCacheStore,
)


GIB = 1024**3
MIB = 1024**2
KIB = 1024


def _profile(
    *,
    family="gemma4",
    max_context_length=100_000,
    full_kv_bytes_per_token=MIB,
    prompt_input_bytes_per_token=4 * KIB,
    materializes_attention_scores=True,
    query_attention_heads=8,
    activation_dtype_bytes=2,
    prefill_step_size=2_048,
    rotating_constant_bytes=0,
    rotating_bytes_per_prefill_token=0,
    fixed_ssm_bytes=0,
):
    return CacheFitProfile(
        family=family,
        allocation_step=256,
        full_kv_bytes_per_token=full_kv_bytes_per_token,
        prompt_input_bytes_per_token=prompt_input_bytes_per_token,
        materializes_attention_scores=materializes_attention_scores,
        query_attention_heads=query_attention_heads,
        activation_dtype_bytes=activation_dtype_bytes,
        prefill_step_size=prefill_step_size,
        rotating_constant_bytes=rotating_constant_bytes,
        rotating_bytes_per_prefill_token=rotating_bytes_per_prefill_token,
        fixed_ssm_bytes=fixed_ssm_bytes,
        max_context_length=max_context_length,
    )


# ---------------------------------------------------------------------------
# Problem A – zero-token fit must propagate as failure, not 4 096
# ---------------------------------------------------------------------------


class TestProblemA_ZeroTokenFit:
    """When memory constraints leave zero tokens available, loading must fail.

    Before the fix: calculate_context_fit() / calculate_dynamic_context_fit()
    silently replace 0 with MIN_FITTED_CONTEXT_TOKENS (4 096) and return a
    successful ContextFitResult.

    After the fix: a zero-token result must raise MemoryError (or a subclass)
    so that the caller can propagate it as a load error.
    """

    def test_calculate_context_fit_raises_on_zero_token_result(self):
        """A validated family that cannot fit any tokens must raise, not silently use 4096."""
        # Craft a scenario where available_prompt_bytes == 0:
        # working_set=10GiB, reserve=3GiB → safe_ceiling=7GiB
        # baseline_bytes = 7GiB (eats the entire safe ceiling)
        profile = _profile(family="gemma4", max_context_length=100_000)

        with pytest.raises(MemoryError, match="does not fit"):
            calculate_context_fit(
                profile,
                working_set_bytes=10 * GIB,
                baseline_bytes=7 * GIB,  # fills safe ceiling → 0 tokens available
            )

    def test_calculate_dynamic_context_fit_raises_on_zero_token_result(self):
        """Dynamic fit also must raise on a zero-token result."""
        profile = _profile(family="gemma4", max_context_length=100_000)

        with pytest.raises(MemoryError, match="does not fit"):
            context_fit.calculate_dynamic_context_fit(
                profile,
                working_set_bytes=10 * GIB,
                baseline_bytes=7 * GIB,  # fills safe ceiling → 0 tokens for all steps
                maximum_prefill_step_size=2_048,
            )

    def test_zero_token_fit_does_not_produce_4096_context_length(self):
        """The 4096 floor must not make a zero-token fit look successful."""
        profile = _profile(family="gemma4", max_context_length=100_000)

        # If the old floor is in place, context_length would be 4096 — not an error.
        # After the fix, this should raise instead.
        try:
            result = calculate_context_fit(
                profile,
                working_set_bytes=10 * GIB,
                baseline_bytes=7 * GIB,
            )
            # If we reach here without error, it must NOT silently return 4096.
            assert result.context_length != 4096, (
                "Zero-token fit must not silently become a 4096-token success"
            )
        except MemoryError:
            pass  # expected after the fix


# ---------------------------------------------------------------------------
# Problem B – configured context must be respected; runtime and cache agree
# ---------------------------------------------------------------------------


class TestProblemB_ConfiguredContext:
    """When max_kv_size is provided, it must be honoured within safe limits."""

    def _make_kit_with_configured_max_kv_size(
        self, monkeypatch, tmp_path, *, max_kv_size, fitted_context
    ):
        """Return a BatchedVisionModelKit with mocked load/fit machinery."""
        loaded_model = SimpleNamespace()
        calls = {}

        monkeypatch.setattr(
            model_kit_module.mlx_vlm.utils,
            "load_model",
            lambda *_args, **_kwargs: loaded_model,
        )
        monkeypatch.setattr(
            model_kit_module,
            "patch_loaded_gemma4_model",
            lambda _model: None,
        )
        monkeypatch.setattr(model_kit_module.mx, "synchronize", lambda: None)
        monkeypatch.setattr(model_kit_module.mx, "clear_cache", lambda: None)

        def fake_fit(**kwargs):
            # Use a real ContextFitResult (not a SimpleNamespace) so that
            # dataclasses.replace() works when _load_model() adjusts
            # context_length to the effective value.
            return ContextFitResult(
                context_length=fitted_context,
                runtime_reserve_bytes=3 * GIB,
                safe_ceiling_bytes=7 * GIB,
            )

        monkeypatch.setattr(
            model_kit_module,
            "fit_batched_vlm_context_result",
            fake_fit,
        )

        kit = object.__new__(BatchedVisionModelKit)
        kit._shutdown = SimpleNamespace(is_set=lambda: True)
        kit._model_path = tmp_path
        kit.model_type = "gemma4"
        kit._uses_gemma4_bidirectional_visual_attention = False
        kit.prefill_step_size = 2_048
        kit._auto_fit_context = True
        kit._configured_max_kv_size = max_kv_size  # the attribute added by the fix
        kit._prompt_cache_store = VlmPromptCacheStore(
            max_kv_size=max_kv_size, enable_disk_cache=False
        )
        kit._calls = calls
        return kit

    def test_configured_context_within_fitted_limit_is_used(
        self, monkeypatch, tmp_path
    ):
        """When configured <= fitted, the runtime must use the configured value.

        Before the fix: effective_context_length is always set to
        fitted_context, ignoring the configured max_kv_size.

        After the fix: when configured <= fitted, effective_context_length
        must equal the configured value.
        """
        configured = 65_536
        fitted = 131_072  # fitted > configured → configured should win

        kit = self._make_kit_with_configured_max_kv_size(
            monkeypatch, tmp_path, max_kv_size=configured, fitted_context=fitted
        )
        kit._load_model()

        assert kit.effective_context_length == configured, (
            f"Expected effective_context_length={configured} (the configured value), "
            f"got {kit.effective_context_length}"
        )

    def test_runtime_and_prompt_cache_use_the_same_effective_context(
        self, monkeypatch, tmp_path
    ):
        """effective_context_length and cache store max_kv_size must agree.

        Before the fix: ensure_max_kv_size() keeps max(configured, fitted),
        while effective_context_length is always fitted – they can disagree.

        After the fix: both must equal the same effective value.
        """
        configured = 65_536
        fitted = 131_072

        kit = self._make_kit_with_configured_max_kv_size(
            monkeypatch, tmp_path, max_kv_size=configured, fitted_context=fitted
        )
        kit._load_model()

        effective = kit.effective_context_length
        cache_max = kit._prompt_cache_store._max_kv_size

        assert effective == cache_max, (
            f"Runtime effective_context_length={effective} disagrees with "
            f"prompt-cache max_kv_size={cache_max}"
        )

    def test_configured_context_exceeding_fitted_limit_raises_load_error(
        self, monkeypatch, tmp_path
    ):
        """When configured > fitted (memory-safe limit), load must fail.

        Before the fix: the fitted value silently wins and the configured
        value is ignored; loading succeeds with a smaller context.

        After the fix: an error is raised because the user asked for more
        context than memory allows.
        """
        configured = 131_072
        fitted = 65_536  # configured > fitted → should be an error

        kit = self._make_kit_with_configured_max_kv_size(
            monkeypatch, tmp_path, max_kv_size=configured, fitted_context=fitted
        )

        with pytest.raises((ValueError, MemoryError), match="exceed|fit|memory"):
            kit._load_model()

    def test_cache_store_ensure_max_kv_size_sets_given_value_directly(self):
        """ensure_max_kv_size sets the given value directly (caller owns resolution).

        After the fix, _load_model() computes the single effective context
        length and passes it to ensure_max_kv_size.  The store must not
        silently override that value by keeping the larger of two inputs.
        """
        configured = 65_536
        effective = 32_768  # caller has already resolved: use the fitted value

        store = VlmPromptCacheStore(max_kv_size=configured, enable_disk_cache=False)
        try:
            store.ensure_max_kv_size(effective)
            # The store should hold the caller-supplied effective value.
            assert store._max_kv_size == effective, (
                f"Cache store max_kv_size should be effective={effective}, "
                f"got {store._max_kv_size}"
            )
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Problem C – prefill planner must enforce the configured (effective) context,
#             not the original fitted context stored in _context_fit_result
# ---------------------------------------------------------------------------


class TestProblemC_PrefillPlannerEnforcesEffectiveContext:
    """ContextFitResult.make_request_prefill_plan checks its own context_length.

    Before the fix: _context_fit_result.context_length is still the fitted
    value (e.g. 131,072) even when effective_context_length is smaller
    (e.g. 65,536 because the user configured it).  A prompt of 70,000 tokens
    passes the planner's check but should be rejected.

    After the fix: _context_fit_result.context_length must equal the effective
    context length so the planner rejects prompts that exceed the configured
    limit.
    """

    def _make_kit_after_load(self, monkeypatch, tmp_path, *, configured, fitted):
        """Return a kit after _load_model() with given configured/fitted contexts."""

        loaded_model = SimpleNamespace()

        monkeypatch.setattr(
            model_kit_module.mlx_vlm.utils,
            "load_model",
            lambda *_args, **_kwargs: loaded_model,
        )
        monkeypatch.setattr(
            model_kit_module,
            "patch_loaded_gemma4_model",
            lambda _model: None,
        )
        monkeypatch.setattr(model_kit_module.mx, "synchronize", lambda: None)
        monkeypatch.setattr(model_kit_module.mx, "clear_cache", lambda: None)

        # Return a real ContextFitResult with context_length == fitted.
        # Include a profile and prefill_step_sizes so the planner's
        # context-length guard is active (profile=None short-circuits early).
        fake_profile = _profile(
            family="gemma4",
            max_context_length=fitted,
            full_kv_bytes_per_token=MIB,
        )
        fake_fit_result = ContextFitResult(
            context_length=fitted,
            runtime_reserve_bytes=3 * GIB,
            safe_ceiling_bytes=7 * GIB,
            profile=fake_profile,
            prefill_step_sizes=(2_048,),
            step_context_limits=((2_048, fitted),),
        )

        monkeypatch.setattr(
            model_kit_module,
            "fit_batched_vlm_context_result",
            lambda **_kwargs: fake_fit_result,
        )

        from mlx_engine.model_kit.batched_vision.prompt_cache.cache_store import (
            VlmPromptCacheStore,
        )

        kit = object.__new__(BatchedVisionModelKit)
        kit._shutdown = SimpleNamespace(is_set=lambda: True)
        kit._model_path = tmp_path
        kit.model_type = "gemma4"
        kit._uses_gemma4_bidirectional_visual_attention = False
        kit.prefill_step_size = 2_048
        kit._auto_fit_context = True
        kit._configured_max_kv_size = configured
        kit._prompt_cache_store = VlmPromptCacheStore(
            max_kv_size=configured, enable_disk_cache=False
        )
        kit._load_model()
        return kit

    def test_context_fit_result_context_length_matches_effective_after_load(
        self, monkeypatch, tmp_path
    ):
        """After _load_model(), _context_fit_result.context_length must equal
        effective_context_length (the configured value), not the original fitted
        value.

        Before the fix: _context_fit_result.context_length remains the fitted
        value (131,072) while effective_context_length is 65,536.
        After the fix: both must equal 65,536.
        """
        configured = 65_536
        fitted = 131_072

        kit = self._make_kit_after_load(
            monkeypatch, tmp_path, configured=configured, fitted=fitted
        )

        assert kit._context_fit_result is not None
        assert kit._context_fit_result.context_length == configured, (
            f"_context_fit_result.context_length should be the effective "
            f"context ({configured}), but got {kit._context_fit_result.context_length}. "
            f"The prefill planner will incorrectly allow prompts up to "
            f"the fitted limit ({fitted}) instead of the configured limit."
        )
        assert kit._context_fit_result.context_length == kit.effective_context_length

    def test_prefill_planner_rejects_prompt_above_configured_context(
        self, monkeypatch, tmp_path
    ):
        """A prompt exceeding the configured context must be rejected by the
        prefill planner even if it is below the fitted context.

        Scenario:
          configured = 65,536  (effective context)
          fitted     = 131,072 (memory-safe limit)
          prompt     = 70,000  tokens (between configured and fitted)

        Before the fix: make_request_prefill_plan checks self.context_length
        which is 131,072, so the 70,000-token prompt passes.
        After the fix: self.context_length is 65,536, so the prompt is rejected
        with ValueError.

        Note: this test only exercises the check; it does not need a full
        prefill profile because the context_length guard fires first.
        """
        configured = 65_536
        fitted = 131_072
        prompt_above_configured = 70_000  # 65,536 < 70,000 < 131,072

        kit = self._make_kit_after_load(
            monkeypatch, tmp_path, configured=configured, fitted=fitted
        )

        # make_request_prefill_plan should raise ValueError because
        # prompt_above_configured > effective context (65,536).
        with pytest.raises(ValueError, match="exceed|context"):
            kit._context_fit_result.make_request_prefill_plan(
                prompt_context_length=prompt_above_configured
            )


# ---------------------------------------------------------------------------
# Problem D – MemoryError from fitting must propagate through the startup path
# ---------------------------------------------------------------------------


class TestProblemD_StartupErrorPropagation:
    """When _load_model raises (MemoryError or ValueError), start() must surface
    the error to the caller.

    _generate_with_exception_handling wraps all exceptions in a plain Exception
    with the traceback string, then sets _startup_complete.  start() checks
    _backend_exception and re-raises.  The original message must be visible in
    the wrapper exception's string.
    """

    def test_memory_error_from_load_propagates_through_startup(
        self, monkeypatch, tmp_path
    ):
        """A MemoryError raised by _load_model must surface when start() returns.

        The generation thread wraps the exception in a generic Exception whose
        message contains the original traceback.  The caller sees an Exception
        (not necessarily a MemoryError), but the error message must reference
        the original cause.
        """
        from threading import Event

        monkeypatch.setattr(
            model_kit_module,
            "install_mlx_compile_cache_cleanup_for_thread",
            lambda: None,
        )
        monkeypatch.setattr(model_kit_module, "set_seed", lambda seed: None)

        # Patch _load_model to raise MemoryError directly.
        def raise_memory_error(self_kit):
            raise MemoryError("model does not fit in available memory")

        monkeypatch.setattr(BatchedVisionModelKit, "_load_model", raise_memory_error)

        kit = object.__new__(BatchedVisionModelKit)
        kit._seed = 0
        kit.model = None  # triggers _load_model() in _generate()
        kit._shutdown = SimpleNamespace(is_set=lambda: False, set=lambda: None)
        kit._startup_complete = Event()
        kit._backend_exception = None
        kit._generation_thread = None
        kit._generation_thread_state = None

        # Minimal stubs so _generate_with_exception_handling can run.
        kit._fail_all_requests = lambda exc: None

        with pytest.raises(Exception, match="does not fit"):
            kit.start()


def test_fit_batched_vlm_context_reraises_memory_error_from_probe(monkeypatch):
    """MemoryError during model profiling must not be swallowed."""

    model = SimpleNamespace(
        language_model=SimpleNamespace(
            model_type="gemma4",
            config=SimpleNamespace(
                max_position_embeddings=100_000,
                num_attention_heads=8,
            ),
        )
    )

    def raise_memory_error(**_kwargs):
        raise MemoryError("insufficient memory during profiling")

    monkeypatch.setattr(context_fit, "_probe_cache_fit_profile", raise_memory_error)
    monkeypatch.setattr(context_fit.mx, "synchronize", lambda: None)
    monkeypatch.setattr(context_fit.mx, "clear_cache", lambda: None)

    with pytest.raises(MemoryError, match="insufficient memory"):
        context_fit._fit_batched_vlm_context(
            model=model,
            prefill_step_size=2_048,
            dynamic_prefill=True,
        )
