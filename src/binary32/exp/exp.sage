def t1():
   R36 = RealField(36)
   print ("static const float t1[][3] = {")
   for i in range(2^7):
      x = R24(i/2^7)
      x0 = x1 = x
      while true:
         h = R36(n(2^x0.exact_rational(),100))
         if h.exact_rational()==R24(h).exact_rational():
            x = x0
            break
         x0 = x0.nextbelow()
         h = R36(n(2^x1.exact_rational(),100))
         if h.exact_rational()==R24(h).exact_rational():
            x = x1
            break
         x1 = x1.nextabove()
      h = R24(h)
      l = R24(n(2^x.exact_rational()-h.exact_rational(),100))
      s = "  {" + get_hex(l) + ", " + get_hex(h) + ", " + get_hex(x) + "},"
      s += " /* i=" + str(i) + " */"
      print (s)
   print ("};")
      
