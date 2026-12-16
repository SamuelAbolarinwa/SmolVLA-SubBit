"""Summarise existing JSON run receipts, including those nested in Kaggle outputs."""
from pathlib import Path
import json,sys,csv
writer=csv.writer(sys.stdout)
writer.writerow(['id','status','stage','device','targets','target_bpw','first10','all50','receipt'])
seen=set()
for root in sys.argv[1:] or ['results','runs']:
    for path in sorted(Path(root).rglob('status.json')):
        record=json.loads(path.read_text())
        if record.get('id') in seen:
            continue
        seen.add(record.get('id'))
        result=record.get('result',{})
        metrics=result.get('metrics',{}).get('recovered',{})
        writer.writerow([record.get('id'),record.get('status'),record.get('stage'),record.get('device'),
            result.get('target_parameters'),result.get('target_bpw'),metrics.get('rmse_first10'),
            metrics.get('rmse_all50'),path])
