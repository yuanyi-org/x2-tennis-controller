#!/usr/bin/env python3
"""Generate disposable ONNX contracts for ROS-free loader regressions.
These are deterministic test fixtures, not trained policies and never target config/rl_model."""
import argparse
from pathlib import Path
import onnx
from onnx import TensorProto, helper

N = 31

def meta(names, scales, anchor_name=None, body_names='torso_link', imu=None):
    pairs = {
      'joint_names': ','.join(f'j{i}' for i in range(N)), 'default_joint_pos': ','.join('0' for _ in range(N)),
      'joint_stiffness': ','.join('1' for _ in range(N)), 'joint_damping': ','.join('1' for _ in range(N)),
      'action_scale': ','.join('1' for _ in range(N)), 'observation_names': ','.join(names),
      'observation_terms_scale': ','.join(map(str, scales)), 'command_names': 'motion',
      'observation_terms_history_length': ','.join('0' for _ in names),
      'observation_terms_flatten_history_dim': ','.join('1' for _ in names),
      'observation_terms_clip': ','.join('-inf;inf' for _ in names), 'body_names': body_names,
    }
    if anchor_name is not None: pairs['anchor_body_name'] = anchor_name
    # Per-term IMU sensor provenance, exactly as the mjlab exporter writes it: one entry per
    # observation term, empty for terms that are not sensor-backed.  `imu` is the
    # (sensor_name, site, body) triple put on the base_ang_vel term.
    if imu is not None:
      name, site, body = imu
      def column(value, term):
        return value if term == 'base_ang_vel' else ''
      pairs['observation_terms_sensor_name'] = ','.join(column(name, t) for t in names)
      pairs['observation_terms_sensor_site'] = ','.join(column(site, t) for t in names)
      pairs['observation_terms_sensor_body'] = ','.join(column(body, t) for t in names)
    return pairs

def constant(name, values, dims, dtype=TensorProto.FLOAT):
    tensor = helper.make_tensor(name + '_v', dtype, dims, values)
    return helper.make_node('Constant', [], [name], value=tensor)

def tracking(path, names, scales, wrong=None, nonfinite=False, anchor_name='torso_link',
             body_names='torso_link', zero_reference=False, imu=None, imu_columns=None):
    width = 2*N + sum({'motion_lookahead':0,'projected_gravity':3,'motion_anchor_ori_b':6,'base_ang_vel':3,'joint_pos':N,'joint_vel':N,'actions':N}[x] for x in names if x != 'command')
    # command is always reference pos/vel in this family
    body_count = len(body_names.split(',')) if body_names else 1
    ins=[helper.make_tensor_value_info('obs', TensorProto.FLOAT if wrong!='input_dtype' else TensorProto.DOUBLE, [1, width]), helper.make_tensor_value_info('time_step', TensorProto.FLOAT, [1,1])]
    # Produce non-zero outputs to pass AllFinite and, for body_quat_w, the new
    # ExtractReferenceQuaternion check.  body_quat_w (index 4) needs identity
    # quaternion rows for valid fixtures.  zero_reference=True leaves them zero
    # so the CPU probe rejects them.
    shapes=[(1,N),(1,N),(1,N),(1,body_count,3),(1,body_count,4),(1,body_count,3),(1,body_count,3)]
    outs=[]; nodes=[]
    output_names=['actions','joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w']
    for i,(name,shape) in enumerate(zip(output_names,shapes)):
      dtype=TensorProto.DOUBLE if wrong=='output_dtype' and i==0 else TensorProto.FLOAT
      actual=list(shape)
      if wrong=='rank' and i==0: actual=[N]
      if wrong=='count' and i==0: actual=[1,N-1]
      vals=None
      # body_quat_w: use identity quaternion (w=1) per body row unless zero_reference
      if name == 'body_quat_w' and body_count > 0 and not zero_reference:
        import math
        vals=[0.0]*int(math.prod(actual))
        for b in range(body_count):
          offset = b * 4
          vals[offset] = 1.0  # w=1
      elif nonfinite and i==0:
        vals=[float('nan')] * int(__import__('math').prod(actual))
      else:
        vals=[0.0] * int(__import__('math').prod(actual))
      nodes.append(constant(name, vals, actual, dtype)); outs.append(helper.make_tensor_value_info(name,dtype,actual))
    g=helper.make_graph(nodes,'synthetic_tracking',ins,outs)
    m=helper.make_model(g, producer_name='x2_loader_fixture', opset_imports=[helper.make_operatorsetid('', 13)])
    m.ir_version = 10
    # Anchor metadata is only attached when the observation plan consumes an anchor.
    uses_anchor = 'motion_anchor_ori_b' in names
    for k,v in meta(names,scales, anchor_name if uses_anchor else None, body_names, imu).items():
      p=m.metadata_props.add();p.key=k;p.value=v
    # Explicit full provenance columns, for cases the (name, site, body) shorthand above
    # cannot express (a deliberately truncated, self-contradicting or partial column).
    if imu_columns is not None:
      for k, v in zip(('observation_terms_sensor_name', 'observation_terms_sensor_site',
                       'observation_terms_sensor_body'), imu_columns):
        if v is None: continue
        p=m.metadata_props.add();p.key=k;p.value=v
    onnx.save(m,path)

def time_shift(path):
  """A gravity161 tracking contract whose `actions` output SHAPE depends on time_step:
  [1,31] when time_step<=0.5 and [1,30] otherwise. The loader probe runs at time_step 0 and
  passes; a later inference at time_step>=1 returns a shorter actual tensor that the runtime
  Ort::Value guard must reject before indexing. Other outputs are constant full-shape."""
  import math
  names=['command','motion_lookahead','projected_gravity','base_ang_vel','joint_pos','joint_vel','actions']
  width=2*N+3+3+N+N+N  # command(2N) + projected_gravity(3) + base_ang_vel(3) + joint_pos + joint_vel + actions
  ins=[helper.make_tensor_value_info('obs',TensorProto.FLOAT,[1,width]),
       helper.make_tensor_value_info('time_step',TensorProto.FLOAT,[1,1])]
  output_names=['actions','joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w']
  shapes=[(1,N),(1,N),(1,N),(1,1,3),(1,1,4),(1,1,3),(1,1,3)]
  nodes=[]
  # actions: If(time_step>0.5) then [1,30] else [1,31]. If needs a SCALAR bool condition.
  nodes.append(constant('half',[0.5],[]))
  nodes.append(helper.make_node('Flatten',['time_step'],['ts_flat'],axis=0))  # [1,1]->[1,1]
  nodes.append(helper.make_node('ReduceMax',['ts_flat'],['ts_scalar'],keepdims=0))  # scalar float
  nodes.append(helper.make_node('Greater',['ts_scalar','half'],['cond']))  # scalar bool
  then_full=helper.make_tensor('af',TensorProto.FLOAT,[1,N-1],[0.0]*(N-1))
  else_full=helper.make_tensor('ae',TensorProto.FLOAT,[1,N],[0.0]*N)
  then_g=helper.make_graph([helper.make_node('Constant',[],['actions_o'],value=then_full)],'then',[],[helper.make_tensor_value_info('actions_o',TensorProto.FLOAT,[1,N-1])])
  else_g=helper.make_graph([helper.make_node('Constant',[],['actions_o'],value=else_full)],'else',[],[helper.make_tensor_value_info('actions_o',TensorProto.FLOAT,[1,N])])
  nodes.append(helper.make_node('If',['cond'],['actions'],then_branch=then_g,else_branch=else_g))
  outs=[helper.make_tensor_value_info('actions',TensorProto.FLOAT,[1,None])]
  for i in range(1,len(output_names)):
    actual=list(shapes[i]); vals=[0.0]*int(math.prod(actual))
    nodes.append(constant(output_names[i],vals,actual)); outs.append(helper.make_tensor_value_info(output_names[i],TensorProto.FLOAT,actual))
  g=helper.make_graph(nodes,'synthetic_time_shift',ins,outs)
  m=helper.make_model(g,producer_name='x2_loader_fixture',opset_imports=[helper.make_operatorsetid('',13)])
  m.ir_version=10
  for k,v in meta(names,[1]*7,None,'torso_link').items(): p=m.metadata_props.add();p.key=k;p.value=v
  onnx.save(m,path)

def main():
  ap=argparse.ArgumentParser();ap.add_argument('out');args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
  base=['command','motion_lookahead','projected_gravity','base_ang_vel','joint_pos','joint_vel','actions']
  anchor164=['command','motion_lookahead','motion_anchor_ori_b','base_ang_vel','joint_pos','joint_vel','actions']
  anchor167=['command','motion_lookahead','projected_gravity','motion_anchor_ori_b','base_ang_vel','joint_pos','joint_vel','actions']
  tracking(out/'gravity161.onnx',base,[1]*7,anchor_name=None)
  tracking(out/'baseline164.onnx',anchor164,[1]*7,anchor_name='torso_link',body_names='torso_link')
  tracking(out/'anchor167.onnx',anchor167,[1]*8,anchor_name='torso_link',body_names='torso_link')
  tracking(out/'scaled164.onnx',anchor164,[1,1,1,.25,1,.05,1],anchor_name='torso_link',body_names='torso_link')
  # Pelvis-anchor fixtures: body_names with pelvis reordered away from index 0 and with
  # torso_link present too, so a fixed-index assumption fails loudly.
  tracking(out/'pelvis164.onnx',anchor164,[1]*7,anchor_name='pelvis',body_names='torso_link,pelvis,head')
  tracking(out/'pelvis167.onnx',anchor167,[1]*8,anchor_name='pelvis',body_names='torso_link,pelvis,head')
  # Reordered body_names still resolves pelvis by name.
  tracking(out/'pelvis_reordered164.onnx',anchor164,[1]*7,anchor_name='pelvis',body_names='head,waist,pelvis,torso_link')
  # Anchor-observing but missing anchor_body_name.
  tracking(out/'missing_anchor164.onnx',anchor164,[1]*7,anchor_name=None,body_names='pelvis,torso_link')
  # Anchor-observing with an unsupported anchor name.
  tracking(out/'unsupported_anchor164.onnx',anchor164,[1]*7,anchor_name='base_link',body_names='base_link,torso_link')
  # Anchor-observing with duplicate body names (pelvis twice).
  tracking(out/'duplicate_body164.onnx',anchor164,[1]*7,anchor_name='pelvis',body_names='pelvis,torso_link,pelvis')
  # Anchor-observing where the anchor body is absent from body_names.
  tracking(out/'missing_body164.onnx',anchor164,[1]*7,anchor_name='pelvis',body_names='torso_link,head')
  tracking(out/'wrong_dtype.onnx',base,[1]*7,'output_dtype',anchor_name=None)
  tracking(out/'wrong_rank.onnx',base,[1]*7,'rank',anchor_name=None)
  tracking(out/'wrong_count.onnx',base,[1]*7,'count',anchor_name=None)
  tracking(out/'nonfinite.onnx',base,[1]*7,nonfinite=True,anchor_name=None)
  # Anchor-observing fixture whose body_quat_w output is all zeros -> CPU probe must
  # reject it via ExtractReferenceQuaternion even though AllFinite passes.
  tracking(out/'zero_reference164.onnx',anchor164,[1]*7,anchor_name='pelvis',
           body_names='head,pelvis,waist', zero_reference=True)
  # IMU-source provenance fixtures.  The torso IMU is site imu_1 on torso_link; the pelvis
  # IMU is site imu_0 on pelvis.  The exporter qualifies the sensor name with the entity.
  tracking(out/'torso_imu164.onnx',anchor164,[1]*7,anchor_name='torso_link',body_names='pelvis,torso_link',
           imu=('robot/imu_1_ang_vel','imu_1','torso_link'))
  tracking(out/'pelvis_imu164.onnx',anchor164,[1]*7,anchor_name='torso_link',body_names='pelvis,torso_link',
           imu=('robot/imu_ang_vel','imu_0','pelvis'))
  # A torso IMU with a pelvis anchor is never trained and must be rejected at load time.
  tracking(out/'torso_imu_pelvis_anchor164.onnx',anchor164,[1]*7,anchor_name='pelvis',
           body_names='pelvis,torso_link', imu=('robot/imu_1_ang_vel','imu_1','torso_link'))
  # Torso IMU plus a gravity term: the runtime has no torso-frame gravity source.
  tracking(out/'torso_imu_gravity167.onnx',anchor167,[1]*8,anchor_name='torso_link',
           body_names='pelvis,torso_link', imu=('robot/imu_1_ang_vel','imu_1','torso_link'))
  # Provenance declared but truncated (one entry short for 7 terms).
  tracking(out/'imu_truncated164.onnx',anchor164,[1]*7,anchor_name='torso_link',body_names='pelvis,torso_link',
           imu_columns=(',,,robot/imu_1_ang_vel,,', ',,,,imu_1,,', ',,,,torso_link,,'))
  # Site and body contradict each other (torso site on the pelvis body).
  tracking(out/'imu_mismatched164.onnx',anchor164,[1]*7,anchor_name='torso_link',body_names='pelvis,torso_link',
           imu_columns=(',,,robot/imu_1_ang_vel,,,', ',,,imu_1,,,', ',,,pelvis,,,'))
  # Partial provenance: the body column is missing entirely.
  tracking(out/'imu_partial164.onnx',anchor164,[1]*7,anchor_name='torso_link',body_names='pelvis,torso_link',
           imu_columns=(',,,robot/imu_1_ang_vel,,,', ',,,imu_1,,,', None))
  # Unknown sensor site behind a known body.
  tracking(out/'imu_unknown_site164.onnx',anchor164,[1]*7,anchor_name='torso_link',body_names='pelvis,torso_link',
           imu=('robot/imu_9_ang_vel','imu_9','torso_link'))
  time_shift(out/'time_shift.onnx')
if __name__=='__main__': main()
