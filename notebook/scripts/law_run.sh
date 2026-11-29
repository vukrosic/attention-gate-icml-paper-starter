# usage: law_run.sh NAME BASE table.npy <train flags...>  -> one line: name, table, val, gain over base, secs
n=$1; b=$2; t=$3; shift 3
nice -n 10 python3 train.py "$@" --gsrc wvol --glr 0.03 --wvfix $t --tag law --threads 8 | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print('$n', '$t', round(r['val'],4), 'gain %+.3f' % ($b-r['val']), r['secs'])"
