"""TetherCache write / GRAB-TAME / gather ops for LTX KV buffers.

Unlike the Wan reference (unrotated K + MemRoPE on read), LTX stores
RoPE-rotated K/V with absolute positions. Slot reshuffles therefore keep
each frame's baked absolute RoPE, which is the correct identity for sparse
long-range recall under absolute rotary embeddings.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from .config import TetherCacheConfig
from .grab import grab_select
from .state import TetherCacheState, TetherRuntime
from .tame import adain_toward_trusted


def tether_write_and_gather(
    kv_cache: Dict[str, Any],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    global_token_start: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mutate ``kv_cache`` for the current chunk and return (k_full, v_full).

    ``q/k/v`` are already RoPE-rotated head tensors ``[B, L, H, D]``.
    ``k_full/v_full`` include historical slots + current chunk (with grad on
    the current slice).
    """
    st: TetherCacheState = kv_cache["tether_state"]
    cfg: TetherCacheConfig = kv_cache["tether_cfg"]
    runtime: TetherRuntime = kv_cache["tether_runtime"]
    frame_seqlen = int(st.frame_seqlen)
    s = int(k.shape[1])
    if s % frame_seqlen != 0:
        raise RuntimeError(
            f"[TetherCache] token length {s} not divisible by "
            f"frame_seqlen={frame_seqlen} ({st.name})"
        )
    chunk_frames = s // frame_seqlen
    current_end = global_token_start + s

    sink_frames = st.sink_size
    memory_frames = st.memory_size
    recent_frames = st.recent_size
    sink_tokens = sink_frames * frame_seqlen
    memory_tokens = memory_frames * frame_seqlen
    recent_tokens = recent_frames * frame_seqlen
    kv_cache_size = kv_cache["k"].shape[1]

    cur_local_end_before = int(kv_cache["local_end_index"].item())
    cur_global_end_before = int(kv_cache["global_end_index"].item())
    is_first_write_of_chunk = current_end > cur_global_end_before

    # ----- Phase A: layout mutation (first write of this chunk only) -----
    if is_first_write_of_chunk:
        if cur_local_end_before + s <= kv_cache_size:
            local_start_index = cur_local_end_before
            local_end_index = local_start_index + s
        else:
            if s > recent_tokens:
                raise RuntimeError(
                    f"[TetherCache] chunk tokens {s} exceed recent region "
                    f"{recent_tokens} ({st.name}). Increase recent_size."
                )
            recent_start_tok = sink_tokens + memory_tokens
            evicted_k = kv_cache["k"][
                :, recent_start_tok : recent_start_tok + s
            ].clone()
            evicted_v = kv_cache["v"][
                :, recent_start_tok : recent_start_tok + s
            ].clone()
            evicted_global_lo = (
                cur_global_end_before // frame_seqlen
            ) - recent_frames

            st.pending_evicted_k = evicted_k
            st.pending_evicted_v = evicted_v
            st.pending_evicted_global_lo = int(evicted_global_lo)
            st.pending_evicted_chunk_frames = chunk_frames

            if recent_tokens - s > 0:
                kv_cache["k"][
                    :, recent_start_tok : recent_start_tok + recent_tokens - s
                ] = kv_cache["k"][
                    :,
                    recent_start_tok + s : recent_start_tok + recent_tokens,
                ].clone()
                kv_cache["v"][
                    :, recent_start_tok : recent_start_tok + recent_tokens - s
                ] = kv_cache["v"][
                    :,
                    recent_start_tok + s : recent_start_tok + recent_tokens,
                ].clone()

            local_start_index = recent_start_tok + recent_tokens - s
            local_end_index = kv_cache_size

        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)
    else:
        local_end_index = int(kv_cache["local_end_index"].item())
        local_start_index = local_end_index - s

    # ----- Phase B: overwrite chunk slot with current pass K/V -----------
    kv_cache["k"][:, local_start_index:local_end_index] = k.detach()
    kv_cache["v"][:, local_start_index:local_end_index] = v.detach()
    kv_cache["end"].fill_(local_end_index)

    # ----- Phase C: GRAB / TAME on context refresh only ------------------
    if bool(runtime.is_context_pass):
        if (not st.cache_filled) and local_end_index == kv_cache_size:
            st._ensure_index_buffer(kv_cache["k"].device)
            if memory_frames > 0:
                init_indices = torch.arange(
                    sink_frames,
                    sink_frames + memory_frames,
                    dtype=torch.long,
                    device=kv_cache["k"].device,
                )
                st.mem_global_frame_index[:memory_frames] = init_indices
                st.mem_occupancy = memory_frames
            st.cache_filled = True
            if cfg.verbose and st.name.endswith("L0"):
                print(
                    f"[TetherCache] {st.name}: cache filled "
                    f"mem={st.mem_occupancy}/{st.memory_size}",
                    flush=True,
                )

        if (
            st.pending_evicted_k is not None
            and st.cache_filled
            and memory_frames > 0
        ):
            _run_grab_admission(
                kv_cache=kv_cache,
                st=st,
                cfg=cfg,
                q_chunk=q,
                evicted_k=st.pending_evicted_k,
                evicted_v=st.pending_evicted_v,
                evicted_global_frame_lo=st.pending_evicted_global_lo,
                chunk_frames=st.pending_evicted_chunk_frames,
                frame_seqlen=frame_seqlen,
                sink_tokens=sink_tokens,
                memory_tokens=memory_tokens,
            )
            st.pending_evicted_k = None
            st.pending_evicted_v = None
            st.pending_evicted_global_lo = -1
            st.pending_evicted_chunk_frames = 0

    # ----- Phase D: gather visible history + current ---------------------
    # History is everything currently in the live local window except the
    # chunk slot we just wrote (current k/v keep grad).
    if local_start_index > 0:
        k_hist = kv_cache["k"][:, :local_start_index].clone()
        v_hist = kv_cache["v"][:, :local_start_index].clone()
        # If the live region extends past the chunk slot (shouldn't in
        # steady state where chunk is at the tail), append the tail too.
        if local_end_index < int(kv_cache["local_end_index"].item()):
            # local_end_index == local_end after write; no trailing region.
            pass
        k_full = torch.cat([k_hist, k], dim=1)
        v_full = torch.cat([v_hist, v], dim=1)
    else:
        k_full = k
        v_full = v

    # Include any tokens between chunk end and local_end that belong to
    # already-written earlier content in warmup (none) / shouldn't happen
    # when chunk is always at the live tail.
    live_end = int(kv_cache["local_end_index"].item())
    if live_end > local_end_index:
        k_tail = kv_cache["k"][:, local_end_index:live_end].clone()
        v_tail = kv_cache["v"][:, local_end_index:live_end].clone()
        k_full = torch.cat([k_full, k_tail], dim=1)
        v_full = torch.cat([v_full, v_tail], dim=1)

    return k_full, v_full


def _run_grab_admission(
    kv_cache: Dict[str, Any],
    st: TetherCacheState,
    cfg: TetherCacheConfig,
    q_chunk: torch.Tensor,
    evicted_k: torch.Tensor,
    evicted_v: torch.Tensor,
    evicted_global_frame_lo: int,
    chunk_frames: int,
    frame_seqlen: int,
    sink_tokens: int,
    memory_tokens: int,
) -> None:
    del memory_tokens  # layout width; occupancy uses mem_used * frame_seqlen
    device = evicted_k.device
    st._ensure_index_buffer(device)

    m_max = st.memory_size
    if m_max <= 0:
        return

    mem_used = st.mem_occupancy
    if mem_used > 0:
        existing_k = kv_cache["k"][
            :, sink_tokens : sink_tokens + mem_used * frame_seqlen
        ]
        existing_idx = st.mem_global_frame_index[:mem_used].to(device)
    else:
        existing_k = evicted_k.new_zeros(
            evicted_k.shape[0], 0, evicted_k.shape[2], evicted_k.shape[3]
        )
        existing_idx = torch.zeros(0, dtype=torch.long, device=device)

    candidate_k = torch.cat([existing_k, evicted_k], dim=1)
    new_indices = torch.arange(
        evicted_global_frame_lo,
        evicted_global_frame_lo + chunk_frames,
        device=device,
        dtype=torch.long,
    )
    candidate_idx = torch.cat([existing_idx, new_indices], dim=0)

    keep_mask, _scores = grab_select(
        q_chunk=q_chunk,
        candidate_k=candidate_k,
        candidate_frame_indices=candidate_idx,
        memory_size=m_max,
        frame_seqlen=frame_seqlen,
        alpha=cfg.alpha,
        score_temperature=cfg.score_temperature,
    )

    selected_positions = torch.nonzero(keep_mask, as_tuple=False).flatten().tolist()
    if not selected_positions:
        st.n_rejections += chunk_frames
        return

    trusted_k = trusted_v = None
    if cfg.tau > 0.0:
        trusted_k_chunks, trusted_v_chunks = [], []
        if sink_tokens > 0:
            trusted_k_chunks.append(kv_cache["k"][:, :sink_tokens].clone())
            trusted_v_chunks.append(kv_cache["v"][:, :sink_tokens].clone())
        if mem_used > 0:
            mem_hi = sink_tokens + mem_used * frame_seqlen
            trusted_k_chunks.append(kv_cache["k"][:, sink_tokens:mem_hi].clone())
            trusted_v_chunks.append(kv_cache["v"][:, sink_tokens:mem_hi].clone())
        if trusted_k_chunks:
            trusted_k = torch.cat(trusted_k_chunks, dim=1)
            trusted_v = torch.cat(trusted_v_chunks, dim=1)

    new_k_list, new_v_list, new_indices_list = [], [], []
    n_admitted_from_evicted = 0
    n_kept_from_existing = 0
    for cand_pos in selected_positions:
        if cand_pos < mem_used:
            tok_lo = sink_tokens + cand_pos * frame_seqlen
            tok_hi = tok_lo + frame_seqlen
            new_k_list.append(kv_cache["k"][:, tok_lo:tok_hi].clone())
            new_v_list.append(kv_cache["v"][:, tok_lo:tok_hi].clone())
            new_indices_list.append(int(candidate_idx[cand_pos].item()))
            n_kept_from_existing += 1
        else:
            ev_off = cand_pos - mem_used
            ev_k_slice = evicted_k[
                :, ev_off * frame_seqlen : (ev_off + 1) * frame_seqlen
            ]
            ev_v_slice = evicted_v[
                :, ev_off * frame_seqlen : (ev_off + 1) * frame_seqlen
            ]
            ev_k_slice, ek_edited = adain_toward_trusted(
                x=ev_k_slice, trusted=trusted_k, tau=cfg.tau
            )
            ev_v_slice, ev_edited = adain_toward_trusted(
                x=ev_v_slice, trusted=trusted_v, tau=cfg.tau
            )
            if ek_edited or ev_edited:
                st.n_edits += 1
            new_k_list.append(ev_k_slice)
            new_v_list.append(ev_v_slice)
            new_indices_list.append(int(candidate_idx[cand_pos].item()))
            n_admitted_from_evicted += 1

    n_new_mem = len(new_k_list)
    new_k = torch.cat(new_k_list, dim=1)
    new_v = torch.cat(new_v_list, dim=1)

    kv_cache["k"][
        :, sink_tokens : sink_tokens + n_new_mem * frame_seqlen
    ] = new_k
    kv_cache["v"][
        :, sink_tokens : sink_tokens + n_new_mem * frame_seqlen
    ] = new_v
    if n_new_mem < m_max:
        kv_cache["k"][
            :,
            sink_tokens + n_new_mem * frame_seqlen : sink_tokens
            + m_max * frame_seqlen,
        ].zero_()
        kv_cache["v"][
            :,
            sink_tokens + n_new_mem * frame_seqlen : sink_tokens
            + m_max * frame_seqlen,
        ].zero_()

    st.mem_occupancy = n_new_mem
    if n_new_mem > 0:
        st.mem_global_frame_index[:n_new_mem] = torch.tensor(
            new_indices_list, dtype=torch.long, device=device
        )
    if n_new_mem < m_max:
        st.mem_global_frame_index[n_new_mem:] = -1

    st.n_admissions += n_admitted_from_evicted
    st.n_rejections += chunk_frames - n_admitted_from_evicted

    if cfg.verbose and st.name.endswith("L0"):
        print(
            f"[TetherCache] {st.name}: admit "
            f"{n_admitted_from_evicted}/{chunk_frames} evicted; keep "
            f"{n_kept_from_existing}/{mem_used}; "
            f"mem={st.mem_occupancy}/{m_max}",
            flush=True,
        )


def alloc_tether_slot(
    batch_size: int,
    num_frames: int,
    frame_seqlen: int,
    heads: int,
    dim_head: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    name: str,
    sink_size: int,
    memory_size: int,
    recent_size: int,
    cfg: TetherCacheConfig,
    runtime: TetherRuntime,
) -> Dict[str, Any]:
    tokens = num_frames * frame_seqlen
    return {
        "k": torch.zeros(
            batch_size, tokens, heads, dim_head, device=device, dtype=dtype
        ),
        "v": torch.zeros(
            batch_size, tokens, heads, dim_head, device=device, dtype=dtype
        ),
        "end": torch.tensor([0], dtype=torch.long, device=device),
        "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
        "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
        "tether_enabled": True,
        "tether_cfg": cfg,
        "tether_runtime": runtime,
        "tether_state": TetherCacheState(
            name=name,
            sink_size=sink_size,
            memory_size=memory_size,
            recent_size=recent_size,
            frame_seqlen=frame_seqlen,
        ),
    }


def reset_tether_caches(kv_caches) -> None:
    """Zero indices / bookkeeping between videos (buffers reused)."""
    for layer in kv_caches:
        for key in ("video_self", "audio_self", "a2v", "v2a"):
            slot = layer.get(key)
            if not slot or not slot.get("tether_enabled"):
                continue
            slot["k"].zero_()
            slot["v"].zero_()
            slot["end"].fill_(0)
            slot["local_end_index"].fill_(0)
            slot["global_end_index"].fill_(0)
            slot["tether_state"].reset()
        for key in ("video_text", "audio_text"):
            text = layer.get(key)
            if text is not None:
                text["is_init"] = False
                text["len"] = 0
