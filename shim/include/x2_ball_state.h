/* Tennis ball state as the SIMULATOR sees it.
 *
 * The measurement publisher must not run a model of its own: one robot, one ball, one racket.
 * So the shim publishes, at every mj_step, the ball's world position together with the body
 * poses the camera and plate frames need.  The publisher only formats this: it composes the
 * camera pose from `head` and its mount, rotates the ball into the optical frame, and adds the
 * delay, noise and dropout that model the real estimator.
 *
 * Written with a seqlock: `sequence` is odd while the payload is being copied and even when it
 * is stable, so a reader that sees the same even value before and after a copy has a coherent
 * packet and never needs a lock.
 */
#ifndef X2_BALL_STATE_H
#define X2_BALL_STATE_H

#include <stdint.h>

#define X2_BALL_STATE_MAGIC 0x424C4C42u /* 'BLLB' */

/* Which pose fields the simulator actually found in the model it steps. */
enum {
  X2_BALL_VALID_BALL    = 1u << 0,
  X2_BALL_VALID_PELVIS  = 1u << 1,
  X2_BALL_VALID_HEAD    = 1u << 2,
  X2_BALL_VALID_RACKET  = 1u << 3,
};

typedef struct {
  uint64_t sequence;   /* seqlock counter, odd while writing */
  uint64_t step;       /* shim step counter, one per mj_step */
  uint64_t wall_ns;    /* CLOCK_REALTIME at the write */
  double   time;       /* simulation time */
  uint32_t magic;      /* X2_BALL_STATE_MAGIC */
  uint32_t valid;      /* X2_BALL_VALID_* bits */
  double   ball[3];    /* ball centre, world frame */
  double   pelvis_pos[3];
  double   pelvis_quat[4]; /* w, x, y, z */
  double   head_pos[3];    /* head_pitch_link, the camera's parent body */
  double   head_quat[4];
  double   racket_pos[3];  /* tennis_racket; the plate frame lives here */
  double   racket_quat[4];
} X2BallState;

#endif
