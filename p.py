import numpy as n
a=n.array([2,3]);
b=n.array([4,5]);

dot=n.sum(a*b);
magA=n.sqrt(n.sum(a**2))
magB=n.sqrt(n.sum(b**2))

cos=dot/(magA*magB)

print(cos)