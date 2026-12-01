# Boxes written by ann_peaks: gnuplot -p ann_peaks.gnu
set size ratio -1
set key opaque bottom
set xrange [-3:3]; set yrange [-3:3]
set xlabel "x"; set ylabel "y"

# outer and inner boxes with a thin white border, so that adjacent boxes stay visible; undetermined
# boxes without, as they are too small for one
box = "using (($1+$2)/2):(($3+$4)/2):(($2-$1)/2):(($4-$3)/2) with boxxyerror"
bord = "border lc rgb 'white' lw 0.3"

plot "ann_peaks_outer.out" @box fs solid 1.0 @bord lc rgb "#d9d9d9" title "outer", \
     "ann_peaks_inner.out" @box fs solid 1.0 @bord lc rgb "#2ca02c" title "inner", \
     "ann_peaks_open.out"  @box fs solid 1.0 noborder lc rgb "#ff7f0e" title "undetermined"

#pause -1 "<ENTER> TO CONTINUE"

set terminal pngcairo size 460,460 font ",11"
#set term pngcairo enhanced transparent font arial 11
set out "ann_peaks.png"
rep
