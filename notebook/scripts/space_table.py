# Two-value volume table: pieces that start a word (leading space) get lo, pieces inside a word get hi. Usage: python3 analysis/space_table.py lo hi out.npy
import sys, numpy as np
from tokenizers import Tokenizer
lo, hi, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]; V = int(sys.argv[4]) if len(sys.argv) > 4 else 1024  # optional 4th arg: vocab 1024 or 4096
tk = Tokenizer.from_file('data/tokenizer.json' if V == 1024 else 'data/v4096/tokenizer.json')
sp = np.array([tk.decode([i]).startswith(' ') for i in range(V)])
np.save(out, np.where(sp, lo, hi).astype(np.float32)); print('word-start pieces', sp.sum())
