#!/usr/bin/env python3
"""Check success censoring, loss after success, and chunk-boundary roughness."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from experiments.episode_metrics import episode_metrics,summarize_episodes

rewards = np.array([[0,4,0,4],[0,0,0,0],[4,4,4,4]])
actions = np.broadcast_to(np.arange(4)[None,:,None,None],(3,4,4,1)).copy()
result = episode_metrics(rewards,actions,4)
np.testing.assert_array_equal(result['success'],[True,False,True])
np.testing.assert_array_equal(result['first_success_chunk'],[1,-1,0])
np.testing.assert_array_equal(result['success_time_capped_steps'],[8,16,4])
np.testing.assert_array_equal(result['success_lost_after_first'],[True,False,False])
np.testing.assert_array_equal(result['success_loss_events'],[1,0,0])
np.testing.assert_array_equal(result['last_five_chunks_success'],[False,False,True])
np.testing.assert_allclose(result['within_chunk_roughness'],0)
np.testing.assert_allclose(result['boundary_roughness'],1)
np.testing.assert_allclose(result['full_sequence_roughness'],.2)
assert summarize_episodes(result)['fraction_losing_success_given_success']==.5
failures = episode_metrics(np.zeros((3,4)),actions,4)
assert summarize_episodes(failures)['median_first_success_upper_step_given_success'] is None
print('Episode metrics passed: censoring, success loss, timing, and within/across-chunk roughness.')
