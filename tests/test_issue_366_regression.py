"""Regression tests for GitHub issue #366.

These tests encode the *intended* behaviour and must FAIL before the fix is
applied, and PASS after.

Problem A – Zero-token fit must not silently become a 4 096-token success.
Problem B – Configured context must be respected; runtime and prompt-cache
            budget must agree on the effective context length; exceeding the
            memory-safe limit must be a hard error.
"""

import json
from queue import Queue
import re
from threading import Event
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.cache import KVCache
import pytest

import mlx_engine.cache_wrapper as cache_wrapper_module
import mlx_engine.generate as generate_module
import mlx_engine.model_kit.batched_vision.model_kit as model_kit_module
import mlx_engine.model_kit.batched_vision.prompt_cache.disk_budget as disk_budget_module
import mlx_engine.model_kit.model_kit as sequential_model_kit_module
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

    Previously, calculate_context_fit() / calculate_dynamic_context_fit()
    silently replaced 0 with a 4 096-token minimum and returned a successful
    ContextFitResult.  A zero-token result must raise MemoryError so that the
    caller can propagate it as a load error.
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


# ---------------------------------------------------------------------------
# Problem E – calculated fit (< 4 096) must not be inflated by a 4 096 floor
#             and must act as the hard ceiling for load response, cache,
#             and prefill planning
# ---------------------------------------------------------------------------


class TestProblemE_CalculatedFitHardCeiling:
    """When memory calculation fits < 4 096 tokens (e.g. 1 024), no 4 096
    floor may inflate it.  The calculated 1 024-token limit must act as the
    hard ceiling across the load response, prompt-cache target, and prefill
    planner.
    """

    @staticmethod
    def _baseline_for_tokens(
        profile: CacheFitProfile,
        *,
        tokens: int,
        step_size: int,
        working_set_bytes: int = 10 * GIB,
    ) -> int:
        safe_ceiling_bytes = working_set_bytes - context_fit.MIN_RUNTIME_RESERVE_BYTES
        peak_per_token = (
            profile.full_kv_bytes_per_token
            + profile.prompt_input_bytes_per_token
            + profile.attention_bytes_per_context_per_prefill_token * step_size
        )
        fixed_bytes = profile.fixed_ssm_bytes + profile.rotating_peak_bytes_for_step(
            step_size
        )
        return safe_ceiling_bytes - fixed_bytes - tokens * peak_per_token

    def _make_kit_running_real_context_fit(
        self,
        monkeypatch,
        tmp_path,
        *,
        max_kv_size: int | None,
        fitted_tokens: int,
        prefill_step_size: int = 2_048,
        max_context_length: int = 100_000,
        working_set_bytes: int = 10 * GIB,
        full_kv_bytes_per_token: int = MIB,
    ) -> BatchedVisionModelKit:
        """Build a kit that runs the real fit_batched_vlm_context_result formula
        while mocking only hardware probing and model weights loading.
        """
        profile = _profile(
            family="gemma4",
            max_context_length=max_context_length,
            full_kv_bytes_per_token=full_kv_bytes_per_token,
            prefill_step_size=prefill_step_size,
        )
        smallest_step = min((prefill_step_size, *context_fit.PREFILL_STEP_CANDIDATES))
        baseline_bytes = self._baseline_for_tokens(
            profile,
            tokens=fitted_tokens,
            step_size=smallest_step,
            working_set_bytes=working_set_bytes,
        )

        loaded_model = SimpleNamespace(
            no_chunked_prefill=False,
            language_model=SimpleNamespace(
                model_type="gemma4",
                config=SimpleNamespace(
                    max_position_embeddings=profile.max_context_length,
                    num_attention_heads=profile.query_attention_heads,
                ),
            ),
        )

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

        monkeypatch.setattr(
            context_fit,
            "_probe_cache_fit_profile",
            lambda **_kwargs: profile,
        )
        monkeypatch.setattr(context_fit.mx, "synchronize", lambda: None)
        monkeypatch.setattr(context_fit.mx, "clear_cache", lambda: None)
        monkeypatch.setattr(context_fit.mx, "get_active_memory", lambda: baseline_bytes)
        monkeypatch.setattr(context_fit.mx, "get_cache_memory", lambda: 0)
        monkeypatch.setattr(
            context_fit.mx,
            "device_info",
            lambda: {"max_recommended_working_set_size": working_set_bytes},
        )

        kit = object.__new__(BatchedVisionModelKit)
        kit.model = None
        kit._seed = 0
        kit._shutdown = SimpleNamespace(is_set=lambda: True)
        kit._model_path = tmp_path
        kit.model_type = "gemma4"
        kit._uses_gemma4_bidirectional_visual_attention = False
        kit.prefill_step_size = prefill_step_size
        kit._auto_fit_context = True
        kit._configured_max_kv_size = max_kv_size
        kit._effective_context_length = None
        kit._context_fit_result = None
        kit._requests = Queue()
        kit._backend_exception = None
        kit._startup_complete = Event()
        kit._generation_thread = None
        kit._generation_thread_state = None
        kit._prompt_cache_store = VlmPromptCacheStore(
            max_kv_size=max_kv_size, enable_disk_cache=False
        )
        kit._prompt_cache_coordinator = SimpleNamespace(
            clear_hot_prompt_cache=lambda: None
        )
        kit._vision_feature_memoizer = SimpleNamespace(clear=lambda: None)
        kit._new_detokenizer = lambda: SimpleNamespace()
        return kit

    def _run_insert(self, monkeypatch, kit: BatchedVisionModelKit, prompt_len: int):
        monkeypatch.setattr(
            model_kit_module,
            "build_prompt_kwargs",
            lambda *_args, **_kwargs: {"inputs_embeds": "embeddings"},
        )
        inserted = {}

        class FakeBatchGenerator:
            def insert(self, prompt, **kwargs):
                inserted["prompt"] = prompt
                inserted.update(kwargs)
                return 1

        response_queue = Queue()
        request = SimpleNamespace(
            rqueue=response_queue,
            max_tokens=16,
            top_logprobs=0,
            sampler=object(),
            logits_processors=[],
            request_id="req",
        )
        prepared_insert = SimpleNamespace(
            request=request,
            prepared_prompt=SimpleNamespace(
                prompt_input_ids=list(range(prompt_len)),
                image_spans=[],
            ),
            restored=None,
        )
        active = {}
        kit._insert_prepared_request(FakeBatchGenerator(), prepared_insert, active)
        return response_queue, inserted, active

    def test_calculate_context_fit_does_not_raise_sub_4096_to_4096(self):
        """calculate_context_fit must return 1 024 directly, not bump to 4 096."""
        profile = _profile(
            family="gemma4", max_context_length=100_000, prefill_step_size=512
        )
        baseline = self._baseline_for_tokens(profile, tokens=1_024, step_size=512)

        result = calculate_context_fit(
            profile,
            working_set_bytes=10 * GIB,
            baseline_bytes=baseline,
        )

        assert result.context_length == 1_024
        assert result.step_context_limits == ((512, 1_024),)

    def test_calculate_dynamic_context_fit_does_not_raise_sub_4096_to_4096(self):
        """calculate_dynamic_context_fit must return 1 024 directly, not bump to 4 096."""
        profile = _profile(
            family="gemma4", max_context_length=100_000, prefill_step_size=2_048
        )
        baseline = self._baseline_for_tokens(profile, tokens=1_024, step_size=512)

        result = context_fit.calculate_dynamic_context_fit(
            profile,
            working_set_bytes=10 * GIB,
            baseline_bytes=baseline,
            maximum_prefill_step_size=2_048,
        )

        assert result.context_length == 1_024
        assert result.step_context_limits[-1] == (512, 1_024)

    def _assert_rejected_configured_exceeds_fit(
        self,
        monkeypatch,
        tmp_path,
        *,
        configured: int,
        fitted: int,
        max_context_length: int = 100_000,
        working_set_bytes: int = 10 * GIB,
        full_kv_bytes_per_token: int = MIB,
    ) -> None:
        """Verify both _load_model() and start() reject configured > fitted."""
        expected_pattern = (
            f"Configured context length \\({configured:,}\\) exceeds the "
            f"memory-safe fitted limit \\({fitted:,}\\)"
        )
        kit = self._make_kit_running_real_context_fit(
            monkeypatch,
            tmp_path,
            max_kv_size=configured,
            fitted_tokens=fitted,
            max_context_length=max_context_length,
            working_set_bytes=working_set_bytes,
            full_kv_bytes_per_token=full_kv_bytes_per_token,
        )

        real_fit = context_fit.fit_batched_vlm_context_result
        captured_fits: list[ContextFitResult | None] = []

        def capture_real_fit(**kwargs):
            fit_result = real_fit(**kwargs)
            captured_fits.append(fit_result)
            return fit_result

        monkeypatch.setattr(
            model_kit_module,
            "fit_batched_vlm_context_result",
            capture_real_fit,
        )

        rejected_error: ValueError | None = None
        try:
            kit._load_model()
        except ValueError as exc:
            rejected_error = exc

        assert len(captured_fits) == 1
        assert captured_fits[0] is not None
        assert captured_fits[0].context_length == fitted
        assert kit._context_fit_result is captured_fits[0]

        assert rejected_error is not None
        assert re.search(expected_pattern, str(rejected_error))
        assert kit.effective_context_length is None

        # Verify the rejection propagates through start() instead of appearing successful.
        kit_start = self._make_kit_running_real_context_fit(
            monkeypatch,
            tmp_path,
            max_kv_size=configured,
            fitted_tokens=fitted,
            max_context_length=max_context_length,
            working_set_bytes=working_set_bytes,
            full_kv_bytes_per_token=full_kv_bytes_per_token,
        )
        kit_start._shutdown = Event()
        kit_start._cache_io_thread = SimpleNamespace(
            start=lambda: None, close=lambda: None
        )
        monkeypatch.setattr(
            model_kit_module,
            "install_mlx_compile_cache_cleanup_for_thread",
            lambda: None,
        )
        monkeypatch.setattr(model_kit_module, "set_seed", lambda _seed: None)
        monkeypatch.setattr(model_kit_module.time, "sleep", lambda _secs: None)
        monkeypatch.setattr(model_kit_module.sys, "exit", lambda _code=0: None)

        captured_fits.clear()
        start_error: Exception | None = None
        try:
            try:
                kit_start.start()
            except Exception as exc:
                start_error = exc

            assert len(captured_fits) == 1
            assert captured_fits[0] is not None
            assert captured_fits[0].context_length == fitted
            assert kit_start._context_fit_result is captured_fits[0]

            assert start_error is not None
            assert re.search(expected_pattern, str(start_error))
            assert isinstance(kit_start._backend_exception, Exception)
            assert kit_start.effective_context_length is None
            assert generate_module.get_runtime_load_info(kit_start) == {}
        finally:
            kit_start._shutdown.set()
            if kit_start._generation_thread is not None:
                kit_start._generation_thread.join(timeout=2)

    def test_reviewer_1024_fit_rejects_2048_configured_context(
        self, monkeypatch, tmp_path
    ):
        """Reviewer scenario: 1 024-token calculated fit must reject 2 048
        configured context instead of accepting it via a 4 096 floor.
        """
        self._assert_rejected_configured_exceeds_fit(
            monkeypatch,
            tmp_path,
            configured=2_048,
            fitted=1_024,
        )

    def test_lmstudio_2191_200k_configured_exceeds_152576_fit(
        self, monkeypatch, tmp_path
    ):
        """Regression test for LM Studio #2191: 200 000 configured context must
        fail model loading when calculated memory fit is 152 576 tokens.
        """
        self._assert_rejected_configured_exceeds_fit(
            monkeypatch,
            tmp_path,
            configured=200_000,
            fitted=152_576,
            max_context_length=262_144,
            working_set_bytes=27 * GIB,
            full_kv_bytes_per_token=16 * KIB,
        )

    def test_unconfigured_1024_fit_caps_load_response_cache_and_prefill_plan(
        self, monkeypatch, tmp_path
    ):
        """When calculated fit is 1 024 and no context is configured, load
        response, disk-cache target, and prefill planner must all cap at 1 024,
        rejecting a 2 048-token prompt while allowing 1 024 tokens.
        """
        kit = self._make_kit_running_real_context_fit(
            monkeypatch,
            tmp_path,
            max_kv_size=None,
            fitted_tokens=1_024,
        )

        kit._load_model()

        assert generate_module.get_runtime_load_info(kit) == {"context_length": 1_024}
        assert kit._prompt_cache_store._max_kv_size == 1_024
        assert kit._context_fit_result is not None
        assert kit._context_fit_result.context_length == 1_024

        # 2 048-token prompt exceeds the 1 024 calculated ceiling and must fail.
        rqueue_bad, inserted_bad, active_bad = self._run_insert(
            monkeypatch, kit, prompt_len=2_048
        )
        rejection = rqueue_bad.get_nowait()
        assert isinstance(rejection, ValueError)
        assert "1,024" in str(rejection)
        assert inserted_bad == {}
        assert active_bad == {}

        # 1 024-token prompt is within the calculated ceiling and must succeed.
        rqueue_ok, inserted_ok, active_ok = self._run_insert(
            monkeypatch, kit, prompt_len=1_024
        )
        assert inserted_ok["prefill_plan"].prompt_context_length == 1_024
        assert inserted_ok["prefill_plan"].segments[-1].end_context_length == 1_024
        assert 1 in active_ok
        assert not isinstance(rqueue_ok.get_nowait(), Exception)

    def test_configured_512_within_1024_fit_enforces_512_across_all_targets(
        self, monkeypatch, tmp_path
    ):
        """When calculated fit is 1 024 and user configures 512, configured
        context must win across load response, cache target, and prefill plan.
        """
        kit = self._make_kit_running_real_context_fit(
            monkeypatch,
            tmp_path,
            max_kv_size=512,
            fitted_tokens=1_024,
        )

        kit._load_model()

        assert generate_module.get_runtime_load_info(kit) == {"context_length": 512}
        assert kit._prompt_cache_store._max_kv_size == 512
        assert kit._context_fit_result is not None
        assert kit._context_fit_result.context_length == 512

        # 768-token prompt (< 1 024 fitted, > 512 configured) must be rejected.
        rqueue_bad, inserted_bad, _ = self._run_insert(monkeypatch, kit, prompt_len=768)
        assert isinstance(rqueue_bad.get_nowait(), ValueError)
        assert inserted_bad == {}

        # 512-token prompt must succeed.
        rqueue_ok, inserted_ok, active_ok = self._run_insert(
            monkeypatch, kit, prompt_len=512
        )
        assert inserted_ok["prefill_plan"].prompt_context_length == 512
        assert 1 in active_ok
        assert not isinstance(rqueue_ok.get_nowait(), Exception)

    def test_configured_1024_equal_to_1024_fit_uses_1024_across_all_targets(
        self, monkeypatch, tmp_path
    ):
        """Exact equality boundary: configured == fitted (1 024 == 1 024) must
        succeed, align load response, cache target, and prefill planner at
        1 024, accept a 1 024-token prompt, and reject a 1 025-token prompt.
        """
        kit = self._make_kit_running_real_context_fit(
            monkeypatch,
            tmp_path,
            max_kv_size=1_024,
            fitted_tokens=1_024,
        )

        kit._load_model()

        assert generate_module.get_runtime_load_info(kit) == {"context_length": 1_024}
        assert kit._prompt_cache_store._max_kv_size == 1_024
        assert kit._context_fit_result is not None
        assert kit._context_fit_result.context_length == 1_024

        # 1 024-token prompt matches the exact boundary and must succeed.
        rqueue_ok, inserted_ok, active_ok = self._run_insert(
            monkeypatch, kit, prompt_len=1_024
        )
        assert inserted_ok["prefill_plan"].prompt_context_length == 1_024
        assert inserted_ok["prefill_plan"].segments[-1].end_context_length == 1_024
        assert 1 in active_ok
        assert not isinstance(rqueue_ok.get_nowait(), Exception)

        # 1 025-token prompt exceeds the 1 024 boundary by 1 and must fail.
        rqueue_bad, inserted_bad, active_bad = self._run_insert(
            monkeypatch, kit, prompt_len=1_025
        )
        rejection = rqueue_bad.get_nowait()
        assert isinstance(rejection, ValueError)
        assert "1,024" in str(rejection)
        assert inserted_bad == {}
        assert active_bad == {}


# ---------------------------------------------------------------------------
# Problem F – omitted max_kv_size on public load_model() must use auto-fit on
#             batched vision kits while keeping the 4,096 default elsewhere
# ---------------------------------------------------------------------------


class TestProblemF_PublicLoadModelMaxKvSizeDefault:
    """Tests through the public generate.load_model() entrypoint."""

    @staticmethod
    def _fake_tokenizer():
        tokenizer = SimpleNamespace(
            eos_token_ids={2},
            eos_token_id=2,
            vocab_size=128,
            decode=lambda _tid: "</s>",
            encode=lambda _text, add_special_tokens=False: [],
            detokenizer=SimpleNamespace(reset=lambda: None),
        )
        tokenizer._tokenizer = SimpleNamespace(eos_token_id=2)
        return tokenizer

    @staticmethod
    def _kv_cache_1_token_8_bytes() -> KVCache:
        cache = KVCache()
        keys = mx.ones((1, 1, 1, 1), dtype=mx.float32)
        cache.state = (keys, keys)
        return cache

    def _setup_public_batched_loader(
        self,
        monkeypatch,
        tmp_path,
        *,
        fitted_tokens: int = 1_024,
        include_vision_config: bool = True,
    ) -> dict[str, object]:
        model_config: dict[str, object] = {
            "model_type": "gemma4",
            "max_position_embeddings": 100_000,
            "num_attention_heads": 8,
            "text_config": {
                "max_position_embeddings": 100_000,
                "num_attention_heads": 8,
            },
        }
        if include_vision_config:
            model_config["vision_config"] = {"hidden_size": 16}
        (tmp_path / "config.json").write_text(json.dumps(model_config))

        profile = _profile(
            family="gemma4",
            max_context_length=100_000,
            prefill_step_size=2_048,
        )
        smallest_step = min((2_048, *context_fit.PREFILL_STEP_CANDIDATES))
        baseline_bytes = TestProblemE_CalculatedFitHardCeiling._baseline_for_tokens(
            profile,
            tokens=fitted_tokens,
            step_size=smallest_step,
            working_set_bytes=10 * GIB,
        )

        fake_tokenizer = self._fake_tokenizer()
        fake_processor = SimpleNamespace(
            tokenizer=SimpleNamespace(
                stopping_criteria=SimpleNamespace(reset=lambda _ids: None)
            )
        )
        loaded_model = SimpleNamespace(
            no_chunked_prefill=False,
            language_model=SimpleNamespace(
                model_type="gemma4",
                config=SimpleNamespace(
                    max_position_embeddings=profile.max_context_length,
                    num_attention_heads=profile.query_attention_heads,
                ),
            ),
        )
        inserted: list[dict[str, object]] = []

        class FakeBatchGenerator:
            def __init__(self, *_args, **_kwargs):
                pass

            def insert(self, prompt, **kwargs):
                inserted.append({"prompt": prompt, **kwargs})
                return len(inserted)

            def close(self):
                pass

        monkeypatch.setattr(
            model_kit_module.mlx_vlm.utils,
            "load_config",
            lambda *_args, **_kwargs: model_config,
        )
        monkeypatch.setattr(
            model_kit_module.mlx_lm.tokenizer_utils,
            "load",
            lambda *_args, **_kwargs: fake_tokenizer,
        )
        monkeypatch.setattr(
            model_kit_module.mlx_vlm.utils,
            "load_image_processor",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr(
            model_kit_module.mlx_vlm.utils,
            "load_processor",
            lambda *_args, **_kwargs: fake_processor,
        )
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
        monkeypatch.setattr(
            model_kit_module,
            "LocalVlmBatchGenerator",
            FakeBatchGenerator,
        )
        monkeypatch.setattr(model_kit_module.mx, "synchronize", lambda: None)
        monkeypatch.setattr(model_kit_module.mx, "clear_cache", lambda: None)
        monkeypatch.setattr(model_kit_module.gc, "collect", lambda: None)
        monkeypatch.setattr(model_kit_module.time, "sleep", lambda _secs: None)
        monkeypatch.setattr(model_kit_module.sys, "exit", lambda _code=0: None)

        monkeypatch.setattr(
            context_fit,
            "_probe_cache_fit_profile",
            lambda **_kwargs: profile,
        )
        monkeypatch.setattr(context_fit.mx, "synchronize", lambda: None)
        monkeypatch.setattr(context_fit.mx, "clear_cache", lambda: None)
        monkeypatch.setattr(context_fit.mx, "get_active_memory", lambda: baseline_bytes)
        monkeypatch.setattr(context_fit.mx, "get_cache_memory", lambda: 0)
        monkeypatch.setattr(
            context_fit.mx,
            "device_info",
            lambda: {"max_recommended_working_set_size": 10 * GIB},
        )
        monkeypatch.setattr(
            disk_budget_module.shutil,
            "disk_usage",
            lambda _path: SimpleNamespace(free=200 * GIB),
        )

        if not include_vision_config:
            mergeable_cache = SimpleNamespace(merge=lambda caches: caches)
            monkeypatch.setattr(
                generate_module,
                "mlx_vlm_load_model",
                lambda *_args, **_kwargs: SimpleNamespace(
                    language_model=SimpleNamespace()
                ),
            )
            monkeypatch.setattr(
                generate_module,
                "make_prompt_cache",
                lambda _language_model: [mergeable_cache],
            )

        return {"inserted": inserted}

    def _assert_batched_kit_context_and_admission(
        self,
        monkeypatch,
        kit: BatchedVisionModelKit,
        *,
        expected_context: int,
        valid_prompt_len: int,
        invalid_prompt_len: int,
    ) -> None:
        # 1. Load response agrees on effective context.
        assert generate_module.get_runtime_load_info(kit) == {
            "context_length": expected_context
        }

        # 2. Prompt-cache target and scaled disk budget agree on effective context.
        assert kit._prompt_cache_store._max_kv_size == expected_context
        budget = kit._prompt_cache_store.budget_update_from_completed_cache(
            [self._kv_cache_1_token_8_bytes()]
        )
        assert budget == 8 * expected_context

        # 3. Prefill plan enforces effective context.
        assert kit._context_fit_result is not None
        assert kit._context_fit_result.context_length == expected_context

        monkeypatch.setattr(
            model_kit_module,
            "build_prompt_kwargs",
            lambda *_args, **_kwargs: {"inputs_embeds": "embeddings"},
        )

        class FakeInsertGenerator:
            def __init__(self):
                self.calls = []

            def insert(self, prompt, **kwargs):
                self.calls.append({"prompt": prompt, **kwargs})
                return len(self.calls)

        fake_generator = FakeInsertGenerator()

        bad_queue = Queue()
        bad_request = SimpleNamespace(
            rqueue=bad_queue,
            max_tokens=16,
            top_logprobs=0,
            sampler=object(),
            logits_processors=[],
            request_id="bad",
        )
        kit._insert_prepared_request(
            fake_generator,
            SimpleNamespace(
                request=bad_request,
                prepared_prompt=SimpleNamespace(
                    prompt_input_ids=list(range(invalid_prompt_len)),
                    image_spans=[],
                ),
                restored=None,
            ),
            {},
        )
        rejection = bad_queue.get_nowait()
        assert isinstance(rejection, ValueError)
        assert f"{expected_context:,}" in str(rejection)
        assert fake_generator.calls == []

        ok_queue = Queue()
        ok_request = SimpleNamespace(
            rqueue=ok_queue,
            max_tokens=16,
            top_logprobs=0,
            sampler=object(),
            logits_processors=[],
            request_id="ok",
        )
        active = {}
        kit._insert_prepared_request(
            fake_generator,
            SimpleNamespace(
                request=ok_request,
                prepared_prompt=SimpleNamespace(
                    prompt_input_ids=list(range(valid_prompt_len)),
                    image_spans=[],
                ),
                restored=None,
            ),
            active,
        )
        assert len(fake_generator.calls) == 1
        assert fake_generator.calls[0]["prefill_plan"].prompt_context_length == (
            valid_prompt_len
        )
        assert 1 in active
        assert not isinstance(ok_queue.get_nowait(), Exception)

    def test_public_load_model_omitted_max_kv_size_uses_calculated_fit_on_batched_vision(
        self, monkeypatch, tmp_path
    ):
        """Calling load_model(path) without max_kv_size on batched vision must
        use the 1,024-token calculated fit rather than failing with 4,096.
        """
        self._setup_public_batched_loader(monkeypatch, tmp_path, fitted_tokens=1_024)

        kit = generate_module.load_model(tmp_path)
        try:
            assert isinstance(kit, BatchedVisionModelKit)
            assert kit._configured_max_kv_size is None
            self._assert_batched_kit_context_and_admission(
                monkeypatch,
                kit,
                expected_context=1_024,
                valid_prompt_len=1_024,
                invalid_prompt_len=1_025,
            )
        finally:
            kit.shutdown()

    def test_public_load_model_omitted_max_kv_size_uses_calculated_fit_on_batchable_text(
        self, monkeypatch, tmp_path
    ):
        """Calling load_model(path) without max_kv_size on batchable text
        models routed to BatchedVisionModelKit must also use the 1,024 fit.
        """
        self._setup_public_batched_loader(
            monkeypatch,
            tmp_path,
            fitted_tokens=1_024,
            include_vision_config=False,
        )

        kit = generate_module.load_model(tmp_path)
        try:
            assert isinstance(kit, BatchedVisionModelKit)
            assert kit._configured_max_kv_size is None
            self._assert_batched_kit_context_and_admission(
                monkeypatch,
                kit,
                expected_context=1_024,
                valid_prompt_len=1_024,
                invalid_prompt_len=1_025,
            )
        finally:
            kit.shutdown()

    def test_public_load_model_explicit_none_uses_calculated_fit(
        self, monkeypatch, tmp_path
    ):
        """Calling load_model(path, max_kv_size=None) must use the 1,024 fit."""
        self._setup_public_batched_loader(monkeypatch, tmp_path, fitted_tokens=1_024)

        kit = generate_module.load_model(tmp_path, max_kv_size=None)
        try:
            assert isinstance(kit, BatchedVisionModelKit)
            assert kit._configured_max_kv_size is None
            self._assert_batched_kit_context_and_admission(
                monkeypatch,
                kit,
                expected_context=1_024,
                valid_prompt_len=1_024,
                invalid_prompt_len=1_025,
            )
        finally:
            kit.shutdown()

    def test_public_load_model_explicit_4096_fails_against_1024_fit(
        self, monkeypatch, tmp_path
    ):
        """Explicit max_kv_size=4096 must still be rejected when calculated fit
        is 1,024 tokens.
        """
        self._setup_public_batched_loader(monkeypatch, tmp_path, fitted_tokens=1_024)

        with pytest.raises(
            Exception,
            match=(
                r"ValueError: Configured context length \(4,096\) exceeds the "
                r"memory-safe fitted limit \(1,024\)"
            ),
        ):
            generate_module.load_model(tmp_path, max_kv_size=4096)

    def test_public_load_model_explicit_512_below_1024_fit_preserves_512(
        self, monkeypatch, tmp_path
    ):
        """Explicit max_kv_size=512 below 1,024 fit must preserve 512 across
        load response, cache budget, and prefill plan.
        """
        self._setup_public_batched_loader(monkeypatch, tmp_path, fitted_tokens=1_024)

        kit = generate_module.load_model(tmp_path, max_kv_size=512)
        try:
            assert isinstance(kit, BatchedVisionModelKit)
            assert kit._configured_max_kv_size == 512
            self._assert_batched_kit_context_and_admission(
                monkeypatch,
                kit,
                expected_context=512,
                valid_prompt_len=512,
                invalid_prompt_len=513,
            )
        finally:
            kit.shutdown()

    def test_public_load_model_explicit_1024_equal_to_1024_fit_succeeds(
        self, monkeypatch, tmp_path
    ):
        """Explicit max_kv_size=1024 matching 1,024 fit must succeed at 1,024."""
        self._setup_public_batched_loader(monkeypatch, tmp_path, fitted_tokens=1_024)

        kit = generate_module.load_model(tmp_path, max_kv_size=1_024)
        try:
            assert isinstance(kit, BatchedVisionModelKit)
            assert kit._configured_max_kv_size == 1_024
            self._assert_batched_kit_context_and_admission(
                monkeypatch,
                kit,
                expected_context=1_024,
                valid_prompt_len=1_024,
                invalid_prompt_len=1_025,
            )
        finally:
            kit.shutdown()

    def test_public_load_model_non_batched_kit_keeps_4096_default_when_omitted(
        self, monkeypatch, tmp_path
    ):
        """When max_kv_size is omitted on a non-batched ModelKit path, it must
        still receive and apply 4,096; explicit None must still pass None.
        """
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen2",
                    "max_position_embeddings": 32_768,
                    "num_attention_heads": 8,
                }
            )
        )
        fake_tokenizer = self._fake_tokenizer()
        cache_sizes_seen: list[int | None] = []

        monkeypatch.setattr(
            generate_module,
            "mlx_vlm_load_model",
            lambda *_args, **_kwargs: SimpleNamespace(language_model=SimpleNamespace()),
        )
        monkeypatch.setattr(
            generate_module,
            "make_prompt_cache",
            lambda _language_model: [SimpleNamespace()],  # no .merge -> sequential
        )
        monkeypatch.setattr(
            sequential_model_kit_module.mlx_lm.utils,
            "load",
            lambda _path: (SimpleNamespace(), fake_tokenizer),
        )
        monkeypatch.setattr(
            sequential_model_kit_module,
            "fix_mistral_pre_tokenizer",
            lambda **_kwargs: None,
        )

        def fake_cache_wrapper_make_prompt_cache(_model, max_kv_size=None):
            cache_sizes_seen.append(max_kv_size)
            return []

        monkeypatch.setattr(
            cache_wrapper_module,
            "make_prompt_cache",
            fake_cache_wrapper_make_prompt_cache,
        )

        kit_omitted = generate_module.load_model(tmp_path)
        try:
            assert type(kit_omitted) is sequential_model_kit_module.ModelKit
            assert kit_omitted.cache_wrapper is not None
            assert kit_omitted.cache_wrapper._max_kv_size == 4096
            assert cache_sizes_seen == [4096]
        finally:
            kit_omitted.shutdown()

        kit_explicit_none = generate_module.load_model(tmp_path, max_kv_size=None)
        try:
            assert type(kit_explicit_none) is sequential_model_kit_module.ModelKit
            assert kit_explicit_none.cache_wrapper is not None
            assert kit_explicit_none.cache_wrapper._max_kv_size is None
            assert cache_sizes_seen == [4096, None]
        finally:
            kit_explicit_none.shutdown()

    def test_public_load_model_auto_fit_disabled_with_omitted_max_kv_size_preserves_opt_out(
        self, monkeypatch, tmp_path
    ):
        """With auto_fit_context=False on batched vision, omitting max_kv_size
        passes None instead of 4096: context fitting is skipped, runtime
        prompts remain unrestricted (prefill_plan=None), and the prompt-cache
        store retains its provisional disk budget instead of scaling to 4,096.
        Explicit max_kv_size=4096 still applies the 4,096 disk budget target
        while leaving runtime prompts unrestricted when auto-fit is disabled.
        """
        self._setup_public_batched_loader(monkeypatch, tmp_path, fitted_tokens=1_024)

        def fail_probe(**_kwargs):
            raise AssertionError("auto-fit should not probe when disabled")

        monkeypatch.setattr(context_fit, "_probe_cache_fit_profile", fail_probe)
        monkeypatch.setattr(
            model_kit_module,
            "build_prompt_kwargs",
            lambda *_args, **_kwargs: {"inputs_embeds": "embeddings"},
        )

        class FakeInsertGenerator:
            def __init__(self):
                self.calls: list[dict[str, object]] = []

            def insert(self, prompt, **kwargs):
                self.calls.append({"prompt": prompt, **kwargs})
                return len(self.calls)

        def make_prepared_request(prompt_len: int) -> tuple[Queue, SimpleNamespace]:
            queue: Queue = Queue()
            request = SimpleNamespace(
                rqueue=queue,
                max_tokens=16,
                top_logprobs=0,
                sampler=object(),
                logits_processors=[],
                request_id=f"req-{prompt_len}",
            )
            prepared = SimpleNamespace(
                request=request,
                prepared_prompt=SimpleNamespace(
                    prompt_input_ids=list(range(prompt_len)),
                    image_spans=[],
                ),
                restored=None,
            )
            return queue, prepared

        kit_omitted = generate_module.load_model(tmp_path, auto_fit_context=False)
        try:
            assert isinstance(kit_omitted, BatchedVisionModelKit)
            assert kit_omitted._configured_max_kv_size is None
            assert kit_omitted._context_fit_result is None
            assert kit_omitted.effective_context_length is None
            assert generate_module.get_runtime_load_info(kit_omitted) == {}
            store_omitted = kit_omitted._prompt_cache_store
            assert store_omitted._max_kv_size is None
            provisional_budget_bytes = store_omitted._max_cache_store_bytes
            assert provisional_budget_bytes == 30 * GIB
            assert store_omitted.snapshot_stats().max_bytes == provisional_budget_bytes
            assert store_omitted._empirical_budget_set is False
            assert (
                store_omitted.budget_update_from_completed_cache(
                    [self._kv_cache_1_token_8_bytes()]
                )
                is None
            )
            assert store_omitted._max_cache_store_bytes == provisional_budget_bytes
            assert store_omitted.snapshot_stats().max_bytes == provisional_budget_bytes
            assert store_omitted._empirical_budget_set is False

            gen_omitted = FakeInsertGenerator()
            queue_omitted, prepared_omitted = make_prepared_request(5_000)
            active_omitted: dict[int, object] = {}
            kit_omitted._insert_prepared_request(
                gen_omitted, prepared_omitted, active_omitted
            )
            assert len(gen_omitted.calls) == 1
            assert gen_omitted.calls[0]["prefill_plan"] is None
            assert 1 in active_omitted
            assert not isinstance(queue_omitted.get_nowait(), Exception)
        finally:
            kit_omitted.shutdown()

        kit_explicit_4096 = generate_module.load_model(
            tmp_path, auto_fit_context=False, max_kv_size=4_096
        )
        try:
            assert isinstance(kit_explicit_4096, BatchedVisionModelKit)
            assert kit_explicit_4096._configured_max_kv_size == 4_096
            assert kit_explicit_4096._context_fit_result is None
            assert kit_explicit_4096.effective_context_length is None
            assert generate_module.get_runtime_load_info(kit_explicit_4096) == {}
            assert kit_explicit_4096._prompt_cache_store._max_kv_size == 4_096
            assert (
                kit_explicit_4096._prompt_cache_store.budget_update_from_completed_cache(
                    [self._kv_cache_1_token_8_bytes()]
                )
                == (8 * 4_096)
            )

            gen_explicit = FakeInsertGenerator()
            queue_explicit, prepared_explicit = make_prepared_request(5_000)
            active_explicit: dict[int, object] = {}
            kit_explicit_4096._insert_prepared_request(
                gen_explicit, prepared_explicit, active_explicit
            )
            assert len(gen_explicit.calls) == 1
            assert gen_explicit.calls[0]["prefill_plan"] is None
            assert 1 in active_explicit
            assert not isinstance(queue_explicit.get_nowait(), Exception)
        finally:
            kit_explicit_4096.shutdown()
