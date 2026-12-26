# How close does a font come to the limits of the text shapers? check.sh DIR FONT LINES
d=$1; t=$(mktemp -d); $d/meter $2 < $3 > $t/m & (printf 'fix the login page \n' | HRX=1 $d/hrx/target/release/hrx $2 2>&1 | grep "^lookup" > $t/l) & $d/hrx/target/release/hrx $2 < $3 > $t/h & wait
cut -f1 $t/m | sort -n | awk '{a[NR]=$1; if($1>.5)h++; if($1>1)o++}END{print "HarfBuzz, share of the strictest allowance per text:",NR,"texts, median",a[int(NR/2)],"p99",a[int(NR*.99)],"max",a[NR],"| over half:",h+0,"| over:",o+0}'
awk '/EXHAUSTED/{e++} /INVALID/{i++} {s+=$6} END{print "HarfRust, setup:",NR,"lookups, dropped",e+0,"invalid",i+0,"| share of the allowance",s/134217728}' $t/l
paste <(cut -f3 $t/h) <(cut -f6 $t/m) | awk '{n++; if($1!=$2)b++}END{print "the two agree on",n-b,"of",n}'; rm -r $t
