import qrcode

for n in range(1, 4):
    img = qrcode.make("table_%d" % n, box_size=12, border=4)
    img.save("/home/yahyaahmad/qr_codes/table_%d.png" % n)
    print("saved table_%d.png" % n)
