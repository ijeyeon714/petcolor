"""Reproducible synthetic V0/V4 tone diagnostics; never establishes real QC limits."""
from io import BytesIO
from pathlib import Path
import json
import sys
import colour
import numpy as np
import pandas as pd
from PIL import Image
from .linearize import inverse_eotf, fit_tone, apply_tone
from .colormodel import fit_model
from .synth import camera_matrix


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261014)
    y = np.array([.035,.13,.28,.45,.65,.88])
    rgb = rng.uniform(.08,.65,(24,3)); rgb[-6:] = y[:,None]
    truth = rgb@camera_matrix('sRGB')
    rows = []
    for exposure in [.7,.85,1.0]:
        for powers in [[1,1,1],[.8,1.1,1.3],[1.3,1.3,1.3]]:
            for quality in [90,98]:
                processed = (rgb*exposure)**np.array(powers)
                encoded = np.rint(colour.models.eotf_inverse_sRGB(processed)*255).astype('uint8')
                tiles = encoded.reshape(4,6,3).repeat(32,0).repeat(32,1)
                stream = BytesIO(); Image.fromarray(tiles).save(stream,format='JPEG',quality=quality,subsampling=0)
                stream.seek(0)
                with Image.open(stream) as image:
                    linear = inverse_eotf(np.asarray(image),'sRGB')
                patches = np.array([np.median(linear[r*32+8:r*32+24,c*32+8:c*32+24],axis=(0,1)) for r in range(4) for c in range(6)])
                tone = fit_tone(patches[-6:],y)
                corrected = apply_tone(patches,tone)
                row = dict(exposure=exposure,powers=str(powers),jpeg_quality=quality,tonecurve_resid=tone.residual,
                           rgb_rmse=float(np.sqrt(np.mean((corrected-rgb)**2))),
                           uncorrected_rgb_rmse=float(np.sqrt(np.mean((patches-rgb)**2))))
                for name in ['M1','M2']:
                    model = fit_model(corrected,truth,np.ones(24),name)
                    row[name+'_cv_de00'] = float(model.cv_de00.mean())
                rows.append(row)
    table = pd.DataFrame(rows); table.to_csv(output/'tone_v0_v4.csv',index=False)
    summary = {key:{'median':float(table[key].median()),'p95':float(table[key].quantile(.95)), 'max':float(table[key].max())}
               for key in ['tonecurve_resid','rgb_rmse','M1_cv_de00','M2_cv_de00']}
    (output/'tone_v0_v4.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    report = '# Synthetic V0/V4 tone validation\n\n18 cases; seed 20261014; exposure 0.70/0.85/1.0; channel tone powers; JPEG quality 90/98.\n\n'
    report += table.to_csv(index=False)+'\n\nDistribution summary:\n\n'+json.dumps(summary,indent=2)
    report += '\n\nThe p95 values are candidate starting points for a separate real-data validation study, not accepted QC limits. No configuration thresholds are changed. These synthetic flat patches omit spatial ISP, real optics and illumination spectra. M1/M2 selection still needs real V4 evidence.\n'
    (output/'tone_v0_v4.md').write_text(report,encoding='utf-8')
    return table


if __name__ == '__main__':
    run(Path(sys.argv[1]))
