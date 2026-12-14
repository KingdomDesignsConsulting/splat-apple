"""Phase 569 replay. Same inputs, exact schedule and metrics, no frame-sized ray tape."""
from pathlib import Path
import sys
import targets566 as src

HERE = Path(__file__).resolve().parent
RUNNER = HERE/"progressive.py"
KERNEL = HERE/"replay569.cpp"
PINS = {
    "progressive.py":"2e160845595349c4d5de67ceff20a38157a427e2488d8426b879f454430fe8cd",
    "replay569.cpp":"80f4502cfed97196e1d823c7cd61483d30d8c1348bad3c9808741ea55319332a",
}
CONTROL = src.fit.DATA/"phase569-384-20261214-222526/report.json"
CONTROL_SHA = "79afbd7b8cb060de6af0ae9128ca034fd3f1dcca5e69a289bfd0d74df4b5ea85"


def scoped():
    for name,pin in PINS.items():
        src.pin(HERE/name,pin)
    src.pin(CONTROL,CONTROL_SHA)
    text = RUNNER.read_text()
    i = text.index("    # Same arithmetic.")
    j = text.index("    file = out/",i)
    text = text[:i]+'    code = KERNEL.read_text()\n'+text[j:]
    for before,after in [
        ("max(rays)<=12000000","max(rays)<=48000000"),
        ("sources=SOURCES,pack=", "sources={**SOURCES,**PINS},work_limit_per_pass=48000000,passes=2,pack="),
        ("    fit.write(out/", """    if args.width==384:
        control = json.loads(CONTROL.read_bytes())
        check(order==control["order"] and scenes==control["scenes"],"Replay differs from recorded control")
    else:
        check(args.validation and args.validation_pin,"Missing replay validation")
    fit.write(out/"""),
        ("    start = monotonic()", """    check(args.width in (384,640,1024),"Training widths only")
    if args.width!=384:
        pin(args.validation,args.validation_pin)
        valid = json.loads(args.validation.read_bytes())
        control = json.loads(CONTROL.read_bytes())
        check(valid["status"]=="PASS" and valid["width"]==384 and valid["source"]==digest(Path(__file__))
              and valid["scenes"]==control["scenes"] and valid["order"]==control["order"],"Replay control mismatch")
    start = monotonic()"""),
        ("    main(cli.parse_args())", """    cli.add_argument("--validation",type=Path)
    cli.add_argument("--validation-pin")
    main(cli.parse_args())"""),
        ("parent=args.pin,width=","control=CONTROL_SHA,validation=args.validation_pin,parent=args.pin,width="),
    ]:
        src.check(text.count(before)==1,"Controller drift")
        text = text.replace(before,after)
    return compile(text,str(RUNNER)+"<replay>","exec")


if __name__=="__main__":
    exec(scoped(),dict(__name__="__main__",__file__=__file__,PINS=PINS,KERNEL=KERNEL,
                       CONTROL=CONTROL,CONTROL_SHA=CONTROL_SHA))

