#include <stdio.h>
#include "dga_infer.h"
int main(void) {
    double h2, ch4, c2h2, c2h4, c2h6;
    while (scanf("%lf %lf %lf %lf %lf", &h2, &ch4, &c2h2, &c2h4, &c2h6) == 5) {
        dga_result_t r = dga_diagnose(h2, ch4, c2h2, c2h4, c2h6);
        printf("%s %s %.6f %.6f %.6f %.6f %.6f %.6f %s\n", r.cls >= 0 ? DGA_CLASS_NAMES[r.cls] : "LAB",
               r.source == DGA_SRC_MODEL ? "model" : "duval", r.prob[0], r.prob[1], r.prob[2], r.prob[3], r.prob[4], r.prob[5], r.duval);
    }
    return 0;
}
