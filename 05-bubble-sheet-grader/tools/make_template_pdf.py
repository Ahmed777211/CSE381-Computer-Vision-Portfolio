from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
W,H=A4
c=canvas.Canvas("assets/answer_sheet_template.pdf",pagesize=A4)
m=12*mm; s=10*mm
# corner markers
for x,y in [(m,H-m-s),(W-m-s,H-m-s),(m,m),(W-m-s,m)]:
    c.rect(x,y,s,s,fill=1,stroke=0)
c.setFont("Helvetica-Bold",15); c.drawCentredString(W/2,H-22*mm,"CSE381 Quiz - Answer Sheet")
c.setFont("Helvetica",10)
c.drawString(30*mm,H-34*mm,"Name: ____________________________"); c.drawString(120*mm,H-34*mm,"ID: _______________")
c.setFont("Helvetica-Oblique",8.5); c.drawCentredString(W/2,H-41*mm,"Fill ONE bubble completely per question with a dark pen. Do not write near the black squares.")
r=3.2*mm; gap=9*mm; rowh=10.5*mm
cols=[(30*mm,1),(115*mm,11)]
top=H-58*mm
c.setFont("Helvetica-Bold",9)
for x0,q0 in cols:
    for k,L in enumerate("ABCD"): c.drawCentredString(x0+14*mm+k*gap,top+6*mm,L)
    for i in range(10):
        y=top-i*rowh
        c.setFont("Helvetica-Bold",10); c.drawRightString(x0+6*mm,y-1.2*mm,f"{q0+i}.")
        for k in range(4):
            c.setLineWidth(1); c.circle(x0+14*mm+k*gap,y,r,fill=0,stroke=1)
c.save()
