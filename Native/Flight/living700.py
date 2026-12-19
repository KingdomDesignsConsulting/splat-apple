"""Paired CPU comparison of two frozen Living Room appearance fits."""
import argparse
import os
from pathlib import Path
import resource
import signal
from time import monotonic

import living660 as prior
from living660 import ablate, fit, np, Image, ImageDraw, ImageFont

OLD = "cb893af5587f577577b38878c4f4fa85660b57279e49eef18a56a9732f56f207"
NEW = "912a71b36da2875bb601c83de4221f88f71f8f7d69e446ca96b039a139bb8a5a"
MODEL = "66b0b68d640c91ef5506edd2f97b655692db83ca7ab996691ea24e0adaac49c8"
LOCALIZE = "3c84bc0c171459465507bfe36593a305adbdf6c8c6dcda507d795d6f23a5d5d0"
EVAL = "afa5339c36c6f56357a4d2f6ab9ea1f72b2e7b8b356a479e96b705c117193be7"
MAP = "ebdb62308996d9784cce2e0ab497749a95109497b37734fb044236082992df14"
SCORE = "7ddea2b5c4c5cb080329f11bfeaa1c128cf91964069bddcaa8b9c7715611cf05"
RENDER = "89656cae7ebec385f33a5c6d1b3ad01bf5e0d5df03bebbf56aeae1eab5337564"


def sheet(panels, out):
    w,h=384,216
    poster=Image.new("RGB",(3*w,len(panels)*(h+34)),"#15171b")
    draw=ImageDraw.Draw(poster)
    font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf",17)
    for j,images in enumerate(panels):
        for i,(label,rgb) in enumerate(zip(("Held-out video frame","Phase 665 fit","Phase 689 fit"),images,strict=True)):
            x,y=i*w,j*(h+34)
            draw.text((x+8,y+7),label,font=font,fill="white")
            poster.paste(Image.fromarray(rgb).resize((w,h),Image.Resampling.LANCZOS),(x,y+34))
    path=out/"flythrough-comparison.jpg"
    with path.open("xb") as f: poster.save(f,format="JPEG",quality=93)
    return fit.digest(path)


def main(a):
    os.umask(0o077)
    start=monotonic()
    signal.alarm(90)
    prior.verified(Path(prior.__file__),RENDER)
    for name,pin in prior.EXACT.items(): prior.verified(Path(__file__).with_name(name),pin)
    old=prior.read(a.old/"report.json",OLD)
    new=prior.read(a.new/"report.json",NEW)
    previous=prior.read(a.score,SCORE)
    ev=prior.read(a.evaluation/"report.json",EVAL)
    mapping=prior.read(a.mapping/"report.json",MAP)
    fit.check(old["status"]==new["status"]=="PASS" and new["base"]==OLD and new["model"]==MODEL and
              new["flythrough_reads"]==old["flythrough_reads"]==0 and not new["gpu"] and new["roundtrip"] and
              new["confirmation_reads"]==0 and ev["eval_only"] and not ev["training_use"] and not mapping["test_reads"],
              "Exact frozen candidate and train/eval scope")
    fit.check(old["map"]==[mapping["trim_files"][key] for key in ("cameras.bin","images.bin","points3D.bin")],
              "Exact original world identity")
    args=argparse.Namespace(model=a.old,model_pin=OLD,poses=a.poses,poses_pin=LOCALIZE,map_receipt_pin=MAP)
    cameras,localization,ordered,baseline=prior.source_data(args)
    fit.check(len(ordered)==previous["tested"]==4 and len(localization["rejected"])==20 and
              previous["poses"]==LOCALIZE and previous["model"]==OLD and
              len(ev["photos"])==24,"Four-pose comparison only")
    fit.check(all(ev["photos"][row["name"]]["sha256"]==row["sha256"] and
                  ev["photos"][row["name"]]["source_frame"]==row["source_frame"]
                  for row in localization["accepted"]+localization["rejected"]),"Sealed sample identity")
    prior.verified(a.new/"living-room.bin",MODEL)
    candidate=np.fromfile(a.new/"living-room.bin","<f4").reshape(-1,16)
    fit.check(candidate.shape==baseline[1].shape and np.isfinite(candidate).all(),"Model dimensions")
    previous_rows={row["index"]:row for row in previous["scores"]}
    scores,panels=[],[]
    a.out.mkdir(mode=0o700)
    exe=ablate.compile_checked(a.out)
    for row in ordered:
        item,images=prior.paired_render(exe,row,localization,cameras,
            [baseline[1],candidate],a.evaluation/"eval-only",a.out)
        old_arm=next(m for m in previous_rows[item["index"]]["arms"] if m["arm"]=="fit")
        fit.check(previous_rows[item["index"]]["target"]==item["target"] and
                  dict(item["arms"][0],arm="fit")==old_arm,"Reproduce exact Phase670 baseline")
        for arm,name in zip(item["arms"],("phase665","phase689"),strict=True): arm["arm"]=name
        scores.append(item)
        panels.append(images)
    pooled={}
    for k,name in enumerate(("phase665","phase689")):
        values=[s["arms"][k] for s in scores]
        pooled[name]=dict(psnr=float(-10*np.log10(np.mean([v["mse"] for v in values]))),
                          ssim=float(np.mean([v["ssim"] for v in values])),
                          occupied=float(np.mean([v["coverage_half"] for v in values])))
    fit.check(pooled["phase665"]==previous["metrics"]["fit"],"Exact pooled baseline")
    before,after=pooled["phase665"],pooled["phase689"]
    qualified=(after["psnr"]>=before["psnr"]+.05 and after["ssim"]>=before["ssim"]-.005 and
               after["occupied"]>=before["occupied"]-.01)
    fit.write(a.out/"report.json",dict(status="PASS",phase=700,source=fit.digest(Path(__file__)),
              old=OLD,candidate=NEW,candidate_bin=MODEL,poses=LOCALIZE,evaluation=EVAL,map=MAP,baseline_scores=SCORE,
              registered=4,rejected=20,tested=4,metrics=pooled,scores=scores,sheet=sheet(panels,a.out),
              baseline_reproduced=True,qualified=qualified,gate=dict(psnr_gain_min=.05,ssim_loss_max=.005,coverage_loss_max=.01),gpu=False,training_updates=0,raw_video_reads=0,
              elapsed=monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("old","new","poses","score","evaluation","mapping","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
