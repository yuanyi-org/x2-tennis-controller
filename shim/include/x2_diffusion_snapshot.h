#ifndef X2_DIFFUSION_SNAPSHOT_H
#define X2_DIFFUSION_SNAPSHOT_H

/*
 * P0 frozen POD packet shared by the read-only simulator snapshot writer (shim/bandhook.c)
 * and the C++ snapshot reader.  The layout is a fixed-layout C structure: both sides include
 * this exact header, so sizeof(X2D5SnapshotPacket) is identical for writer and reader.
 *
 * Coherence protocol: a seqlock.  The writer increments `sequence` to an odd value before it
 * writes any other field and to an even value after it finishes; the reader samples the
 * sequence before and after the copy and rejects a torn read (odd or changed sequence).  The
 * writer never writes physics, forces or release state from this path.
 *
 * Invalidation contract (explicit, never inferred):
 *   - operator reset / trial start: bump `trial_generation`; the previous trial's packet is
 *     stale even if the numbers look plausible;
 *   - mjModel delete / reload / mismatch: set `flags` with X2_D5_SNAPSHOT_FLAG_INVALIDATED
 *     and bump `trial_generation`;
 *   - a reader whose expected model identity differs from `model_identity` must reject the
 *     packet; do not substitute zeros or a reference pose.
 *
 * Frame contract:
 *   - root quaternion is wxyz, normalized;
 *   - root linear/angular velocity and every body position/linear velocity are world frame;
 *   - body entries are LINK ORIGINS (mju xpos), not centers of mass; the writer converts any
 *     COM-centered MuJoCo velocity to the link origin explicitly;
 *   - body order is the frozen 20-body contract order; `name` is the resolved exact body name.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define X2_D5_SNAPSHOT_MAGIC 0x58324435u /* ASCII "X2D5" as a little-endian uint32 */
#define X2_D5_SNAPSHOT_VERSION 1u
#define X2_D5_SNAPSHOT_BODY_COUNT 20u
#define X2_D5_SNAPSHOT_BODY_NAME_CAP 64u
#define X2_D5_SNAPSHOT_MODEL_NAME_CAP 64u

/* flags bit 0: the packet was explicitly invalidated (reset-crossing or model mismatch). */
#define X2_D5_SNAPSHOT_FLAG_INVALIDATED 0x1u

typedef struct X2D5BodySnapshot
{
  char name[X2_D5_SNAPSHOT_BODY_NAME_CAP];  /* exact resolved body name, NUL terminated */
  float position_world[3];                  /* link origin, world frame */
  float linear_velocity_world[3];           /* link-origin linear velocity, world frame */
} X2D5BodySnapshot;

typedef struct X2D5SnapshotPacket
{
  uint32_t magic;        /* X2_D5_SNAPSHOT_MAGIC */
  uint32_t version;      /* X2_D5_SNAPSHOT_VERSION */
  uint32_t size;         /* sizeof(X2D5SnapshotPacket) as written by the writer */
  uint32_t flags;        /* X2_D5_SNAPSHOT_FLAG_* bits */

  uint64_t sequence;     /* seqlock: odd while a write is in progress */

  int64_t capture_time_us;   /* monotonic capture time, same domain as the reader clock */
  uint64_t trial_generation; /* increments on operator reset / trial start / model reload */
  uint64_t model_identity;   /* stable identity of the stepped mjModel */
  char model_name[X2_D5_SNAPSHOT_MODEL_NAME_CAP];
  int32_t model_identity_valid; /* 0 until the stepped model identity is resolved */
  int32_t reserved0;            /* keep the following 64-bit fields aligned; write 0 */

  double sim_time_seconds;  /* the stepped mjData time */
  uint64_t sim_step;        /* the stepped mjData step counter */
  uint64_t sample_id;       /* strictly increasing per published snapshot */

  uint32_t body_count;      /* must equal X2_D5_SNAPSHOT_BODY_COUNT when ready */
  uint32_t reserved1;       /* write 0 */

  float root_position[3];
  float root_quaternion_wxyz[4];
  float root_linear_velocity_world[3];
  float root_angular_velocity_world[3];

  X2D5BodySnapshot bodies[X2_D5_SNAPSHOT_BODY_COUNT];
} X2D5SnapshotPacket;

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* X2_DIFFUSION_SNAPSHOT_H */
