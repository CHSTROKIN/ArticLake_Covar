import os
from typing import Optional, Iterator, Tuple
import hashlib
import numpy as np 
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class CacheManager:
    """[MIDDLEWARE] Manages stateful disk-based chunk caching for processed streams."""
    
    def __init__(self, cache_dir: Optional[str] = None, cache_enabled: bool = True):
        self.cache_dir = cache_dir or self._default_cache_dir()
        self.cache_enabled = cache_enabled

    def _default_cache_dir(self) -> str:
        return os.path.join(os.getcwd(), ".cache")

    def make_stream_key(self, **kwargs) -> str:
        key_str = "|".join(f"{k}:{v}" for k, v in sorted(kwargs.items()))
        return hashlib.sha256(key_str.encode()).hexdigest()[:16]

    def is_complete(self, stream_key: str) -> bool:
        if not self.cache_enabled:
            return False
        return os.path.exists(os.path.join(self.cache_dir, stream_key, "_COMPLETE"))

    def peek_resume_time(self, stream_key: str) -> Optional[pd.Timestamp]:
        """Return the last timestamp from the most recent intact chunk, or None.
        Walks backward over chunks so a corrupted tail (from a crash mid-write)
        falls back to the previous good chunk instead of forcing a full restart.
        """
        if not self.cache_enabled:
            return None
        cache_path = os.path.join(self.cache_dir, stream_key)
        if not os.path.isdir(cache_path):
            return None
        chunk_idx = 0
        while os.path.exists(os.path.join(cache_path, f"chunk_{chunk_idx:05d}.npz")):
            chunk_idx += 1
        for idx in range(chunk_idx - 1, -1, -1):
            chunk_file = os.path.join(cache_path, f"chunk_{idx:05d}.npz")
            try:
                with np.load(chunk_file, allow_pickle=True) as data:
                    T_loaded = data["T"].tolist()
                if len(T_loaded) > 0:
                    return pd.Timestamp(T_loaded[-1])
            except Exception as e:
                logger.warning(f"peek_resume_time: chunk {chunk_file} unreadable ({e}); trying earlier chunk.")
        return None

    def iter_cached(self, stream_iterator: Iterator, stream_key: str) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]]:
        """Yields from cache if available; resumes seamlessly; marks complete."""
        if not self.cache_enabled:
            yield from stream_iterator
            return

        cache_path = os.path.join(self.cache_dir, stream_key)
        os.makedirs(cache_path, exist_ok=True)
        
        complete_flag = os.path.join(cache_path, "_COMPLETE")
        is_complete = os.path.exists(complete_flag)
        
        chunk_idx = 0
        last_yielded_time = None
        
        while True:
            chunk_file = os.path.join(cache_path, f"chunk_{chunk_idx:05d}.npz")
            if not os.path.exists(chunk_file):
                break
                
            logger.debug(f"Loading chunk {chunk_idx} from cache.")
            try:
                data = np.load(chunk_file, allow_pickle=True)
                X, Y = data["X"], data["Y"]
                V = data.get("V", np.array([]))
                PS = data.get("PS", np.array([]))
                PE = data.get("PE", np.array([]))
                T_loaded = data["T"].tolist()
                if len(T_loaded) > 0:
                    last_yielded_time = pd.Timestamp(T_loaded[-1])

                yield X, Y, V, PS, PE, T_loaded
                chunk_idx += 1
            except Exception as e:
                logger.warning(f"Corrupted chunk {chunk_file} (likely from an interrupted run): {e}. Stopping cache read.")
                break

        if is_complete:
            logger.info(f"Stream '{stream_key}' cache is COMPLETE. Finished reading.")
            return
        
        if last_yielded_time is not None:
            logger.info(f"Cache incomplete. Fast-forwarding stream to surpass {last_yielded_time}...")
            
        for X_stream, Y_stream, V_stream, PS_stream, PE_stream, T_stream in stream_iterator:
            if len(T_stream) == 0:
                continue

            chunk_end_time = pd.Timestamp(T_stream[-1])

            if last_yielded_time is not None and chunk_end_time <= last_yielded_time:
                logger.debug(f"Skipping stream chunk ending at {chunk_end_time} (already cached).")
                continue

            chunk_file = os.path.join(cache_path, f"chunk_{chunk_idx:05d}.npz")
            tmp_file = chunk_file.replace(".npz", "_tmp.npz")

            logger.info(f"Processed and caching new chunk {chunk_idx}.")
            try:
                T_iso = np.array([t.isoformat() for t in T_stream])
                np.savez_compressed(tmp_file, X=X_stream, Y=Y_stream, T=T_iso, V=V_stream, PS=PS_stream, PE=PE_stream)
                os.replace(tmp_file, chunk_file)
            except Exception as e:
                logger.error(f"Failed to cache chunk {chunk_idx}: {e}")

            yield X_stream, Y_stream, V_stream, PS_stream, PE_stream, T_stream
            chunk_idx += 1

        logger.info(f"Stream '{stream_key}' fully processed. Writing _COMPLETE flag.")
        with open(complete_flag, "w") as f:
            f.write("DONE")