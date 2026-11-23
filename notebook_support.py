"""Display explicitly labelled historical notebook output payloads."""
from pathlib import Path
import json
from IPython.display import display

ROOT = Path(__file__).resolve().parent


def show_historical_outputs(notebook, cell_index):
    record = json.loads((ROOT / 'evidence/notebook_outputs.json').read_text(encoding='utf-8'))[notebook]
    cell = next(cell for cell in record['cells'] if cell['index'] == cell_index)
    print(f"HISTORICAL OUTPUT: {record['original_path']}, original cell {cell_index}. "
          'Replayed from saved evidence; the original code was not executed here.')
    for output in cell['outputs']:
        if output['output_type'] == 'stream':
            text = output['text']
            print(''.join(text) if isinstance(text, list) else text, end='')
        elif output['output_type'] in ['display_data', 'execute_result']:
            data = {key: ''.join(value) if isinstance(value, list) else value
                    for key, value in output['data'].items()}
            display(data, raw=True, metadata=output.get('metadata', {}))
        else:
            raise ValueError('Unexpected saved error output; inspect the original evidence.')
