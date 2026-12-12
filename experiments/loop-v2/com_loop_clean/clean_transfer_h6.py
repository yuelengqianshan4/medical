"""Transfer the byte-locked H6 endpoint while the other clean arms are pending."""
import sys

import clean_transfer as transfer


if __name__ == "__main__":
    transfer.SCRIPT = "experiments/loop-v2/com_loop_clean/clean_transfer_h6.py"
    if len(sys.argv) == 1:
        transfer.relay_public_certificates()
    elif sys.argv[1:] in (["--source"], ["--destination"]):
        transfer.SRC /= "hepatic_release"
        transfer.DST /= "nodule_h6_input"
        transfer.FILES = ("H_6x2_clean.pt",)
        transfer.remote(sys.argv[1] == "--destination")
    else:
        raise SystemExit("Run clean_transfer_h6.py without arguments on the local workstation")
