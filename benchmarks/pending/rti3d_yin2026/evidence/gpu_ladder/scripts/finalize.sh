#!/bin/bash
# Post-processing of the RTI3D GPU ladder: environment record, analysis, figures, manifest, bundle.
# Run only after POST_GPU_DONE is in the post-GPU log (which itself follows G2_DONE).
set -u
R=/data/adnum_cuda/repos/TensorLBM
B=benchmarks/pending/rti3d_yin2026
W=/data/adnum_cuda/work/rti3d
L=/data/adnum_cuda/logs
cd $W
V=/data/adnum_cuda/venv/bin/python
echo "start $(date -u +%FT%TZ) G2_DONE count: $(grep -c G2_DONE $L/rti_g2.log) POST_GPU_DONE count: $(grep -c POST_GPU_DONE $L/rti_post_gpu.log)"
md5sum rti_plots.py rti_analyze.py rti_tables.py rti_manifest.py finalize_env.py g0_cpu_compare.py post_gpu.sh fp32_droplets.py | cut -c1-32
echo "droplet receipts: $(grep -c DROP_DONE $L/rti_g0_fp32_droplets.log 2>/dev/null) preflight.json: $(ls g0-fp32-droplets/preflight.json 2>/dev/null)"
rm -rf bundle && mkdir -p bundle/analysis bundle/figures bundle/scripts bundle/g0 bundle/g0-fp32 bundle/g0-fp32-droplets bundle/guard bundle/timing bundle/logs bundle/receipts
$V -m py_compile finalize_env.py rti_manifest.py rti_analyze.py rti_tables.py rti_plots.py g0_cpu_compare.py fp32_droplets.py && echo PYC_OK
$V finalize_env.py bundle/environment.json > /dev/null 2>&1; echo "env rc=$?"
LADDER="g1-nl16 g1-nl25 g1-nl50 g1-nl50-fp32 g2-nl100-fp32"
VAR="g2-nl50-random-at01-re1000-dsm g2-nl50-random-at01-re1000-nodsm g2-nl50-at05-re100 g2-nl50-at05-re500 g2-nl50-at05-re1000 g2-nl50-at01-re1000 g2-nl50-at03-re1000 g2-nl50-at07-re1000"
$V g0_cpu_compare.py $W/g0-fp64/preflight.json $R/$B/evidence/p1 $W/g0-fp32/preflight.json $R/$B/evidence/p1 $W/g0-fp32-droplets/preflight.json $R/$B/evidence/p1 > bundle/g0/gpu_vs_cpu_receipts.txt 2>&1; echo "g0cmp rc=$?"
$V rti_analyze.py $W $LADDER --compare g1-nl50-fp32 g1-nl50 > bundle/analysis/analysis_ladder.txt 2>&1; echo "ladder rc=$?"
$V rti_analyze.py $W --conv 16:g1-nl16 25:g1-nl25 25:g1-nl25 50:g1-nl50 50:g1-nl50 100:g2-nl100-fp32 16:g1-nl16 50:g1-nl50 25:g1-nl25 100:g2-nl100-fp32 16:g1-nl16 100:g2-nl100-fp32 > bundle/analysis/convergence.txt 2>&1; echo "conv rc=$?"
$V rti_analyze.py $W g2-nl50-random-at01-re1000-dsm g2-nl50-random-at01-re1000-nodsm > bundle/analysis/analysis_dsm_pair.txt 2>&1
$V rti_analyze.py $W g2-nl50-at05-re100 g2-nl50-at05-re500 g2-nl50-at05-re1000 g1-nl50 > bundle/analysis/analysis_re_sweep.txt 2>&1
$V rti_analyze.py $W g2-nl50-at01-re1000 g2-nl50-at03-re1000 g2-nl50-at07-re1000 > bundle/analysis/analysis_at_sweep.txt 2>&1
$V rti_tables.py $W $LADDER $VAR > bundle/analysis/tables.md 2>&1; echo "tables rc=$?"
echo "analysis done $(date -u +%T)"
for g in g2-nl100-fp64 g2-nl150-fp32 g2-nl150-fp64 g2-nl200-fp32 g2-nl200-fp64; do
  { echo "\$ python $B/run_cac.py ... --nl ${g#g2-nl} (see scripts/g2.sh or scripts/post_gpu.sh); exit code recorded in logs/rti_g2.log"; grep -v "UserWarning\|_raw_device_count_nvml\|^  " $W/$g.log | tail -12; echo "wall: $(cat $W/$g.time)"; } > bundle/guard/$g.log
done
cp *.time bundle/timing/
cp g0.sh g1.sh g2.sh post_gpu.sh finalize.sh rti_analyze.py rti_tables.py rti_plots.py rti_manifest.py finalize_env.py g0_cpu_compare.py fp32_droplets.py fp32_droplets.sh bundle/scripts/
cp -r g0-fp64/. bundle/g0/
cp -r g0-fp32/. bundle/g0-fp32/
[ -f g0-fp32-droplets/preflight.json ] && cp -r g0-fp32-droplets/. bundle/g0-fp32-droplets/
if [ -d g0-fp32-droplets-attempt1 ]; then mkdir -p bundle/g0-fp32-droplets-attempt1 && cp -r g0-fp32-droplets-attempt1/. bundle/g0-fp32-droplets-attempt1/; fi
cp $L/rti_g0.log $L/rti_g0_fp32.log $L/rti_g0_fp32_droplets.log $L/rti_g1.log $L/rti_g2.log $L/rti_post_gpu.log bundle/logs/
[ -f $L/rti_g0_fp32_droplets_attempt1.log ] && cp $L/rti_g0_fp32_droplets_attempt1.log bundle/logs/
rm -rf figures && mkdir figures
$V rti_plots.py $W figures --ladder g1-nl16=NL16-fp64 g1-nl25=NL25-fp64 g1-nl50=NL50-fp64 g2-nl100-fp32=NL100-fp32 --fp g1-nl50-fp32 g1-nl50 \
  --group "dsm_on_off=g2-nl50-random-at01-re1000-nodsm:DSM-off,g2-nl50-random-at01-re1000-dsm:DSM-on" \
  --group "re_sweep_at05=g2-nl50-at05-re100:Re-100,g2-nl50-at05-re500:Re-500,g2-nl50-at05-re1000:Re-1000,g1-nl50:Re-5000" \
  --group "at_sweep_re1000=g2-nl50-at01-re1000:At-0.1,g2-nl50-at03-re1000:At-0.3,g2-nl50-at07-re1000:At-0.7" 2>&1 | tail -6
cp figures/*.png bundle/figures/
echo "figures done $(date -u +%T)"
for r in g1-nl16 g1-nl25; do
  mkdir -p bundle/receipts/$r && cp $r/config.json $r/history.csv $r/result.json $r/slice_*.npz $r/volume_*.npz bundle/receipts/$r/ && cp $r.log bundle/receipts/$r/console.log
done
for r in g1-nl50 g1-nl50-fp32 g2-nl100-fp32 $VAR; do
  mkdir -p bundle/receipts/$r && cp $r/config.json $r/history.csv $r/result.json bundle/receipts/$r/ && cp $r.log bundle/receipts/$r/console.log
done
wc -c */[!s]*.log 2>/dev/null | tail -16 | cut -c1-80
MAN="g0-fp64 g0-fp32"; [ -f g0-fp32-droplets/preflight.json ] && MAN="$MAN g0-fp32-droplets"
$V rti_manifest.py $W bundle/manifest $MAN g1-nl16 g1-nl25 g1-nl50 g1-nl50-fp32 g2-nl100-fp32 $VAR 2>&1 | tail -20
echo "manifest done $(date -u +%T)"
du -sh bundle | cut -f1
rm -f /data/adnum_cuda/work/rti3d_bundle.tar.gz
tar czf /data/adnum_cuda/work/rti3d_bundle.tar.gz -C $W bundle || echo "TAR_FAILED"
echo "tar tf count: $(tar tzf /data/adnum_cuda/work/rti3d_bundle.tar.gz | wc -l)"
sha256sum /data/adnum_cuda/work/rti3d_bundle.tar.gz | cut -c1-64
stat -c "%s bytes %y" /data/adnum_cuda/work/rti3d_bundle.tar.gz
echo "end $(date -u +%FT%TZ)"
echo FINALIZE_DONE
