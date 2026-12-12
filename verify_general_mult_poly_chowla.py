#!/usr/bin/env python3
"""Exact finite checks and numerical experiments for the moving-phase estimates."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import ast
import cmath
import json
import math
import itertools as it
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

CHECKS = Counter()
REJECTIONS = []


class VerificationError(ArithmeticError):
    """Raised on a failed finite identity."""


def require(condition, label, detail=None):
    if not condition:
        raise VerificationError((label, detail))
    CHECKS[label] += 1


def reject(label, condition):
    if condition:
        raise VerificationError(("negative control accepted", label))
    REJECTIONS.append(label)


def hygiene():
    src = Path(__file__).read_text(encoding="utf8")
    tree = ast.parse(src)
    bad_pass = sum(isinstance(n, ast.Pass) for n in ast.walk(tree))
    markers = sum(src.upper().count(w) for w in ("TO"+"DO", "FIX"+"ME"))
    stubs = 0
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = [b for b in n.body if not (isinstance(b, ast.Expr)
                    and isinstance(b.value, ast.Constant))]
            stubs += int(not body or (len(body) == 1 and isinstance(body[0], ast.Return)
                         and isinstance(body[0].value, ast.Constant)))
        if isinstance(n, ast.Constant) and n.value is Ellipsis:
            stubs += 1
        if isinstance(n, ast.Name) and n.id in ("NotImplementedError", "NotImplemented"):
            stubs += 1
    mocked = sum(isinstance(n, ast.Assert) or (isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id in ("require", "reject")
                 and isinstance(n.args[0 if n.func.id == "require" else 1], ast.Constant))
                 for n in ast.walk(tree))
    result = [bad_pass, markers, stubs, mocked]
    require(not any(result), "source hygiene", result)
    return result


def budgets(full):
    # Powers of R. The two omission counts and the band count are
    # coefficients of log R. The two charge budgets multiply (log R)^2.
    rho = F(1, 2**36)
    sigma = F(1, 100000)
    d0 = 2*rho
    alpha, lower, top = F("0.01"), F("0.05"), F("0.06")
    mass, count, t = top-lower, F("0.08"), F("0.20")
    K, S = F("0.004"), F("0.025")
    M = 2**16
    nu = alpha+M*rho
    lo2, hi2 = F(2,3), F(3,4)
    # log 2 = 2 atanh(1/3). Bound the omitted positive terms geometrically.
    first = sum(2*F(1,3)**(2*j+1)/(2*j+1) for j in range(6))
    tail = 2*F(1,3)**13/13/(1-F(1,9))
    require(lo2 < first < first+tail < hi2, "log bounds")
    require(nu == alpha+F(1,2**20) and alpha < nu < F(".011") < lower,
            "band separation")
    require(5*nu < top and nu < F(".02"), "MRT modulus and height")
    require(top-d0 > lower and count-top+d0 > 0, "top bin sampling")
    require(K < mass < S and mass+nu-alpha < F(".011"), "auxiliary mass")
    require(mass/2-K*hi2 > F(".001") and S*lo2-mass > F(".001") > d0,
            "two Chernoff tails")
    require(F(".1")-2*F(".011") > F(".07"), "randomization distance")
    require(F(1,3)-F(1,12) > F(".1"), "Liouville distance")
    require(count*K == F(".00032") > F(".00030") > F(".00029") > 0,
            "marked choice exponent")
    require(t*rho < count*K, "history multiplicity")
    require(F(".00029")/(2*S) == F(".0058") > d0+F(".005") > rho,
            "return density saving")
    require(count+top < t and count < t, "localized trace root")
    require(t+count+top == F(".34") < F(".35") < F(".38") < F(".40"),
            "walk count and inclusion-exclusion")
    require(t+nu < F(".35") and t < F(".38"), "other labels and trace error")
    require(F(".4")+top < F(".47") < F(".5") < F(".6") < F(".62") < 1,
            "CRT and inverse Weyl heights")
    require(4**2*F(4,M) == F(1, 2**10), "centered moment per band")
    require(d0-rho*hi2 > rho and 5*rho*lo2-d0 > rho, "two transfer margins")
    # Maximal guaranteed saving from the two affine constraints in d.
    best_d = (5*lo2+hi2)*rho/2
    best_rate = best_d-rho*hi2
    require(best_rate == 5*rho*lo2-best_d and best_rate >= d0-rho*hi2,
            "top band optimization")
    require(min(d0-rho*hi2, 5*rho*lo2-d0) == F(5,4)*rho, "chosen top band")
    require(F(1,4)-nu-rho*hi2 > rho, "rectangle summation")
    rough, split = F(".00999"), F(".0001")
    require(rough < alpha and 4*rough < 10 and 4*rough < 1, "sieve truncation")
    require(4*rough < 4*alpha and 4*rough/4 == rough, "rough fourth moment")
    require(F(".07")/20 > F(1,700) and alpha > F(1,700), "MRT decay")
    require(F(1,700)/4 == F(1,2800), "Parseval cost")
    m1 = split-sigma-rho*hi2
    m2 = rough+F(1,2800)-nu-split-sigma-rho*hi2
    require(min(m1,m2) > F(".00008") > rho, "small-height margins")
    optimal_split = (rough+F(1,2800)-nu)/2
    require(optimal_split-sigma-rho*hi2 >= min(m1,m2), "Fourier split optimum")
    reject("single band gives a power", 5*lo2*0-d0 > rho)
    reject("loss of upper omissions", -rho*hi2 > rho)
    reject("too many old prime slots", t*F(1,100) < count*K)
    reject("unrestricted dense fourth moment", F(1,2800) > nu+split+sigma)
    require(F(1,10)*10 == 1 and F(1,10)-F(4,100) > 0, "height example")
    exponents = {}
    A, E = 1, 1
    maxdegree = 48 if full else 12
    for k in range(1,maxdegree+1):
        if k >= 2:
            old_a, old_e = A, E
            A = 100*k*old_a
            E = A+(2*A+2)*old_e
            fexp, gexp = 3*old_a, 3+3*old_a
            require(2*F(1,10**3) < F(1,4*10**2), "difference threshold")
            require((2+fexp+gexp)*k <= A and 2+2*fexp+2*gexp <= A,
                    "gap and bounded lengths")
            require(2+fexp+gexp <= A and E-A == (2*A+2)*old_e,
                    "common denominator induction")
        delta = F(1,16*k*(2*k+1))
        G = F(2*E+4)/delta
        B = 2**k*G+E+6
        require(E-delta*(G-E) < -1 and G>E, "modular exceptional fraction")
        require(E+5 > E+2 and (2**k-1)*G+E+5 < B, "real drift and rational cascade")
        prodexp = 0
        for j in range(k,0,-1):
            prodexp = 2*prodexp+G
            require(prodexp == (2**(k-j+1)-1)*G, "descending denominators")
            eps = F(1,8*j)
            require(4*j*eps <= F(1,2) and F(1,2*j)-eps >= F(1,4*j) >= delta,
                    "divisor losses")
            vand = math.comb(2*j+1,2)
            require(vand == j*(2*j+1) and F(1,2*vand) >= delta, "Vandermonde degree")
            a = (F(1,j+1)+F(1,j))/2
            require(1-a*(j+1)<0<1-a*j, "Taylor block exponents")
        theta = sigma/B
        rate = rho*theta
        require(theta*B == sigma and 0<rate<rho<1, "optimal scale and log exponent")
        reject("larger rescaling at degree "+str(k), (theta+theta/100)*B <= sigma)
        if k<=5:
            exponents[str(k)] = dict(A=A,E=E,G=int(G),B=int(B),c=str(rate))
    require(exponents["1"]["B"]==583 and exponents["2"]["B"]==773728,
            "computed height cutoffs")
    for s in range(4,130):
        for even in (4,6,8,14,1000):
            require(F(even-1,s+2) >= F(even,2*s), "return fraction")
            require(F(1,2) + (F(1,2)-F(1,even)) + F(1,even) == 1,
                    "Holder exponents")
    return dict(degrees=maxdegree, powers=exponents, top_optimum=str(best_d),
                optimum_margin=str(best_rate), fourier_margin=str(min(m1,m2)),
                fourier_optimum=str(optimal_split))


def primes_of(n):
    ans=[]
    p=2
    while p*p<=n:
        if n%p==0:
            ans.append(p)
            while n%p==0:
                n//=p
        p+=1
    if n>1:
        ans.append(n)
    return tuple(ans)


def omega_power(n):
    s=0
    for p in primes_of(n):
        while n%p==0:
            n//=p
            s+=1
    return s


def turn(n,side):
    # Two distinct completely multiplicative fourth-root functions.
    total=0
    for p in primes_of(n):
        v=0
        while n%p==0:
            n//=p
            v+=1
        total+=v*((p//2+1) if side else (p%7+2))
    return total%4


def product_choices(bands):
    return [math.prod(v) for v in it.product(*bands)]


def subsets(seq):
    return it.chain.from_iterable(it.combinations(seq,j) for j in range(len(seq)+1))


def exact_recovery(full):
    # Phase represented in Q/Z. Formal sums at these phases agree coefficientwise.
    bands=((7,11),(13,17))
    divisors=(3,5)
    mass_d = sum(F(1,d) for d in divisors)
    v = [sum(F(1,p) for p in row) for row in bands]
    all_mass = mass_d*math.prod(v)
    X=7 if full else 3
    h=2
    def phase(n,u):
        r=pow(u,-1,4)*n%4
        return (F(r*r+2*r,4)+F(n**3,31*u**3)-F(n,23*u))%1
    def endpoints(n,u):
        return F(turn(n,0)+turn(n+h*u,1)-turn(u,0)-turn(u,1),4)
    actual=defaultdict(F)
    expanded=defaultdict(F)
    desired=defaultdict(F)
    uncompensated=defaultdict(F)
    for d in divisors:
        for qs in it.product(*bands):
            ell=d*math.prod(qs)
            for vertex in range(d,X*ell+1,d):
                e0=(endpoints(vertex,ell)+phase(vertex,ell))%1
                scale=F(1,ell*X)/all_mass
                centered=math.prod(F(int(vertex%q==0))-F(1,q) for q in qs)
                actual[e0]+=scale*centered
                for I in subsets(range(len(qs))):
                    z=math.prod(qs[i] for i in I)
                    r=ell//z
                    if vertex%r:
                        continue
                    n=vertex//r
                    require(e0==(endpoints(n,z)+phase(n,z))%1,"partial dilation")
                    expanded[e0]+=scale*F((-1)**len(I),z)
                    if not I:
                        uncompensated[(e0+F(turn(ell,0)+turn(ell,1),4))%1]+=scale
    for I in subsets(range(len(bands))):
        vz=math.prod(v[i] for i in I)
        for z in product_choices([bands[i] for i in I]):
            for n in range(1,X*z+1):
                desired[(endpoints(n,z)+phase(n,z))%1]+=F((-1)**len(I),X*z*z)/vz
    require(actual==expanded==desired,"full expansion including means")
    original=Counter((endpoints(n,1)+phase(n,1))%1 for n in range(1,X+1))
    reject("drop complex compensation",uncompensated=={a:F(b,X) for a,b in original.items()})
    for z in (F(0), F(-1), F(2,5), F(-3,4), F(1)):
        u=(1+z)/2
        require(u-(1-u)==z and 0<=u<=1,"unit convexification")
    reject("independent prime copy at a square", F(1,2)**2 == F(1,2)*1+F(1,2)*(-1)**2)
    return len(actual)


def crt_checks(full):
    primes=(2,3,5,7,11)
    P=math.prod(primes)
    J=2
    ds=[math.prod(x) for x in it.combinations(primes,J)]
    A=sum(F(1,d) for d in ds)
    require(sum(F(1,p) for p in primes)**J-math.factorial(J)*A ==
            sum(F(1,p*p) for p in primes),"collision mass")
    counts=Counter()
    for d in ds:
        for n in range(P):
            counts[d*(13*n+4)%P]+=F(1,d*P)/A
    for v in range(P):
        s=sum(v%p==0 for p in primes)
        require(counts[v]==F(math.comb(s,J),P)/A,"biased endpoint law")
        for r in range(5):
            b=sum((-1)**j*math.comb(s,j) for j in range(r+1))
            require(abs(b-int(s==0))<=math.comb(s,r+1), "Bonferroni next layer")
            if r%2==0:
                require(b>=int(s==0),"upper sieve")
    for p in (5,7,11,13):
        forbidden=sum((x*y*z*(x+y-z))%p==0 for x,y,z in it.product(range(p),repeat=3))
        require(4*p**2-6*p<=forbidden<=4*p**2,"four hyperplanes")
    for p in (3,5,7):
        for length in range(1,6 if full else 5):
            for offsets in it.product(range(min(4,p)),repeat=length):
                val=sum(math.prod(p*int((n+x)%p==0)-1 for x in offsets) for n in range(p))
                exact=F(val,p**(length+1))
                if length==1:
                    require(exact==0,"singleton")
                require(abs(exact)<=F(2**length,p**len(set(offsets))),"multiple residue mean")
    # A forced old residue after a different step.
    for p,cur,h in ((7,15,2),(11,21,3),(17,55,6)):
        for start,old in it.product(range(p),repeat=2):
            only=(old-start)*pow(h*cur,-1,p)%p
            require([d for d in range(p) if (start+h*cur*d-old)%p==0]==[only],
                    "old-residue prescription")
    return P


def walk_checks(full):
    pool=(2,3,5,7)
    choices=[math.prod(c) for c in it.combinations(pool,2)]
    factors={d:set(primes_of(d)) for d in choices+[33,2,3,5,17,19,31,29]}
    tot=Counter()
    def inspect(vertices,labels,signs):
        n=len(labels)
        require(vertices[0]==vertices[-1] and sum(a*b for a,b in zip(labels,signs))==0,
                "closure")
        require(all(v%d==0 and u==v+eps*d for v,u,d,eps in
                    zip(vertices,vertices[1:],labels,signs)), "incidence and signs")
        tot["closed"]+=1
        used=set().union(*(factors[u] for u in labels))
        D=math.prod(used)
        membership=[{p for p in used if v%p==0} for v in vertices]
        J=len(factors[labels[0]])
        S=max(4,max(len(a)-J for a in membership))
        for k in range(1,5 if full else 4):
            num=sum(s*(D//d)**k for s,d in zip(signs,labels))
            require(F(num,D**k)==sum(F(s,d**k) for s,d in zip(signs,labels)),
                    "clearing common squarefree denominator")
            C=Counter()
            already=set()
            sets=[set() for _ in range(3)]
            for i,(d,s) in enumerate(zip(labels,signs)):
                if i and labels[i-1]==d:
                    sets[0].add(i)
                for p in factors[d]:
                    C[p]=(C[p]+s*pow(d//p,-k,p))%p
                    if C[p]==0:
                        sets[1].add(i)
                for p in (membership[i+1]-membership[i]) & already:
                    require(d%p==(-s*vertices[i])%p,"returning divisor residue")
                    sets[2].add(i)
                already.update(factors[d])
            for p in used:
                require(num%p==C[p]*pow(D//p,k,p)%p,"local charge congruence")
            if num:
                tot["nonresonant"]+=1
                continue
            tot["resonant"]+=1
            require(all(C[p]==0 for p in used),"charges cleared")
            assigned=set()
            for i in range(n-1):
                if i in sets[1] or labels[i+1]==labels[i]:
                    continue
                p=min(factors[labels[i]]-factors[labels[i+1]])
                require(p in membership[i+1] and p not in membership[i+2],
                        "charged loss")
                r=next(j for j in range(i+2,n) if p in membership[j+1])
                require((r,p) not in assigned and r in sets[2],"first return injection")
                assigned.add((r,p))
            per_step=Counter(j for j,p in assigned)
            for r in sets[2]:
                require(per_step[r]<=len(membership[r+1])-J,
                        "joint capacity")
            tot["assigned"]+=len(assigned)
            n1,n2,n3=map(len,sets)
            union=len(set().union(*sets))
            require(n-1<=n1+n2+S*n3<=(S+2)*union and 2*S*union>=n,"marked density")
    def extend(vertices,labels,signs):
        v=vertices[-1]
        if len(labels)==len(signs):
            if v==vertices[0]:
                inspect(vertices,labels,signs)
            return
        sign=signs[len(labels)]
        for d in choices:
            if v%d==0 and v+sign*d>0:
                extend(vertices+[v+sign*d],labels+[d],signs)
    for n in ([4,6,8] if full else [4,6]):
        for v in range(1,235 if full else 98):
            extend([v],[],[1,-1]*(n//2))
    # A word loses 5 and 7 in one move, then recovers both together.
    inspect([1120,1155,1122,1155,1120],[35,33,33,35],[1,-1,1,-1])
    require(set(primes_of(1155))-set(primes_of(1122))=={5,7},"two simultaneous returns")
    # A fully paired word outside the dyadic restriction.
    inspect([30,36,30,40,30],[6,6,10,10],[1,-1,1,-1])
    inspect([223822,223839,223820,223851,223822],[17,19,31,29],[1,-1,1,-1])
    if full:
        # Concatenate two differently scaled rectangles at a common CRT start.
        # The p copies contribute the original reciprocal sum and q reversed
        # copies contribute its negative. No signed label cancels individually.
        p,q=3037,3323
        base=(17,11,13,19)
        labels=[a*p for a in base]*p+[a*q for a in reversed(base)]*q
        signs=[1,-1]*(len(labels)//2)
        common=17*19*p*q
        v=next(m*common for m in range(1,144)
               if (m*common+17*p)%11==0 and (m*common+6*p)%13==0)
        for d in set(labels):
            factors[d]=set(primes_of(d))
        require(all(len(factors[d])==2 and 32768<=d<65536 for d in set(labels)),
                "long rectangle dyad")
        require(not set(labels[::2]).intersection(labels[1::2]),"no signed label pairing")
        vertices=[v]
        for d,sgn in zip(labels,signs):
            vertices.append(vertices[-1]+sgn*d)
        require(all(max(a,b)<=100000000000*d for a,b,d in
                    zip(vertices,vertices[1:],labels)),"long rectangle cutoff")
        before=tot.copy()
        inspect(vertices,labels,signs)
        require(tot["resonant"]-before["resonant"]==1 and
                tot["nonresonant"]-before["nonresonant"]==3,
                "degree one without pairings")
        tot["unpaired_length"]=len(labels)
    # Two triangles give a closed even walk that is not a reciprocal relation.
    inspect([10,12,15,10,12,15,10],[2,3,5,2,3,5],[1,1,-1,1,1,-1])
    require(tot["nonresonant"]>0 and tot["assigned"]>0,"non-vacuous walk checks")
    reject("closure implies resonance",F(1,2)+F(1,3)-F(1,5)==0)
    return dict(tot)


def polynomial_checks(full):
    # A nontrivial affine substitution in every summand of a trace polynomial.
    tuples=[(5,1,0),(7,-1,-2),(11,1,5),(13,-1,-1)]
    D=math.prod(a for a,b,c in tuples)
    m,v=19,-4
    for k in range(1,9 if full else 5):
        coeff=[F((i+1)**2,2*i+1) for i in range(k+1)]
        mat=[[sum(F(math.comb(j,i)*m**i*s*(v+c)**(j-i),u**j) for u,s,c in tuples)
              if j>=i else F(0) for j in range(k+1)] for i in range(k+1)]
        shifted=[sum(a*b for a,b in zip(row,coeff)) for row in mat]
        for i in range(1,k+1):
            require(all((D**k*b).denominator==1 for b in mat[i]),"matrix denominator")
            require(mat[i][i]==m**i*sum(F(s,u**i) for u,s,c in tuples),
                    "phase diagonal")
        for n in (1,3,13,37):
            require(sum(y*n**j for j,y in enumerate(shifted)) ==
                    sum(s*sum(a*F(v+m*n+c,u)**j for j,a in enumerate(coeff))
                        for u,s,c in tuples), "translated walk polynomial")
        recovered=[F(0)]*(k+1)
        for i in range(k,0,-1):
            recovered[i]=(shifted[i]-sum(mat[i][j]*recovered[j]
                                          for j in range(i+1,k+1)))/mat[i][i]
        require(recovered[1:]==coeff[1:],"triangular inversion")
    count=0
    D=15 if full else 8
    for x,y,z in it.product(range(D,2*D),repeat=3):
        w=x+y-z
        if not D<=w<2*D:
            continue
        for j in range(1,7 if full else 4):
            a=(x**j+y**j)*(z*w)**j-(x*y)**j*(z**j+w**j)
            diff=F(1,x**j)+F(1,y**j)-F(1,z**j)-F(1,w**j)
            require(diff*(x*y*z*w)**j==a,"rectangle clearing")
            require(abs(diff)>=F(j*(j+1)*abs(x-z)*abs(y-z),(2*D)**(j+2)),
                    "rectangle convexity")
            require((diff==0)==(z in (x,y)),"only real diagonals")
            for q in (4,9,12,25,27,35,49,64,125):
                if math.gcd(q,x*y*z*w)==1:
                    r=pow(x,-j,q)+pow(y,-j,q)-pow(z,-j,q)-pow(w,-j,q)
                    require((a-r*pow(x*y*z*w,j,q))%q==0,"modular rectangle")
            count+=1
    # Vandermonde divisibility for roots including coincident classes.
    for j,q,x,y in it.product((1,2,3,4),(8,9,12,16,27,35),(1,5),(1,7)):
        if math.gcd(x*y,q)>1:
            continue
        s=x+y
        co=[0]*(2*j+1)
        for b in range(j+1):
            term=math.comb(j,b)*s**(j-b)*(-1)**b
            co[j+b]+=(x**j+y**j)*term
            co[b]-=(x*y)**j*term
        co[j]-=(x*y)**j
        g=q
        for a in co:
            g=math.gcd(g,a)
        require(co[0]==-(x*y*s)**j and g<=math.gcd(s,q)**j,"content bound")
        roots=[z for z in range(q*(2*j+2)) if math.gcd(z*(s-z),q)==1
               and sum(b*z**i for i,b in enumerate(co))%q==0][:2*j+1]
        require(len(roots)==2*j+1,"root supply")
        det=math.prod(b-a for a,b in it.combinations(roots,2))
        require(det%(q//g)==0 and 0<det<=(max(roots)-min(roots))**(j*(2*j+1)),
                "Vandermonde adjugate test")
    # Odd powers can have a large exceptional content when x+y is zero.
    reject("odd degree has a uniform unit constant coefficient",math.gcd((1+8)**3,9)==1)
    return count


def gauss_add(a,b):
    return (a[0]+b[0],a[1]+b[1])


def gauss_mul(a,b):
    return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])


def conjugate(a):
    return (a[0],-a[1])


def rotate(i):
    return ((1,0),(0,1),(-1,0),(0,-1))[i%4]


def normalized_trace(full):
    # Work after diagonal similarity with W^{-1}C. Clear one common
    # denominator everywhere. Matrix entries and path products are Gaussian integers.
    reports=[]
    zero=(0,0)
    for bands,ds,Y,X in (((),(3,5,7),4,15),(((3,5,7),),(1,),4,8),
                          (((3,5),(7,11)),(1,),32,2)):
        entries=[]
        weights={}
        scale=1
        for d in ds:
            for qs in it.product(*bands):
                label=d*math.prod(qs)
                if not Y<=label<2*Y:
                    continue
                vprod=math.prod(sum(F(1,p) for p in band) for band in bands)
                for u in range(d,label*X+1,d):
                    v=u+label
                    w1=sum(u%p==0 for p in ds)
                    w2=sum(v%p==0 for p in ds)
                    weights[u]=w1
                    weights[-v]=w2
                    unit=rotate((pow(label,-1,4)*u)**2-turn(label,0)-turn(label,1))
                    cent=math.prod(F(int(u%p==0))-F(1,p) for p in qs)
                    coeff=F(Y,label)*cent/vprod
                    entries.append((u,-v,unit,coeff))
                    for w in (w1,w2):
                        q=(coeff/w).denominator
                        scale=scale*q//math.gcd(scale,q)
        rows=defaultdict(dict)
        target=zero
        for u,v,unit,c in entries:
            for a,b,wgt in ((u,v,unit),(v,u,conjugate(unit))):
                val=scale*c/weights[a]
                require(val.denominator==1,"Gaussian scaling")
                rows[a][b]=gauss_mul((int(val),0),wgt)
            target=gauss_add(target,gauss_mul(gauss_mul((int(c*scale),0),unit),
                                       rotate(turn(u,0)+turn(-v,1))))
        recovered=zero
        for i in rows:
            for j,x in rows[i].items():
                y=gauss_mul((weights[i],0),x)
                require(y==conjugate(gauss_mul((weights[j],0),rows[j][i])),
                        "weighted Hermitian symmetry")
                if i>0:
                    recovered=gauss_add(recovered,gauss_mul(y,rotate(turn(i,0)+turn(-j,1))))
        require(recovered==target and target!=zero,"nonzero bilinear form")
        def recurse(start,v,depth,acc):
            if depth==0:
                return acc if v==start else zero
            total=zero
            for u,val in rows[v].items():
                total=gauss_add(total,recurse(start,u,depth-1,gauss_mul(acc,val)))
            return total
        tracepowers=[]
        for t in ((4,6) if full else (4,)):
            tr=zero
            enumerated=zero
            for root in rows:
                vec={root:(1,0)}
                for i in range(t):
                    nxt=defaultdict(lambda:zero)
                    for node,value in vec.items():
                        for dest,x in rows[node].items():
                            nxt[dest]=gauss_add(nxt[dest],gauss_mul(value,x))
                    vec=nxt
                tr=gauss_add(tr,vec.get(root,zero))
                enumerated=gauss_add(enumerated,recurse(root,root,t,(1,0)))
            require(tr==enumerated and tr[1]==0 and tr[0]>0,"matrix versus walk trace")
            an=sum(w for u,w in weights.items() if u>0)
            bn=sum(w for u,w in weights.items() if u<0)
            lhs=(target[0]**2+target[1]**2)**(t//2)
            rhs=3**(t//2)*an**(t//2)*bn**(t//2-1)*2*Y*max(weights.values())*tr[0]
            require(lhs<=rhs,"localized spectral inequality")
            tracepowers.append([t,str(F(tr[0],scale**t))])
        reports.append(dict(bands=len(bands),edges=len(entries),moments=tracepowers))
    return reports


def frequency_tests():
    # Multiplication of Laurent polynomials checks Parseval without roundoff.
    zs=(11,13,15,17,19)
    phases={z:rotate((z//2)**2+z//3) for z in zs}
    for h in (1,-1,5,-5):
        poly=defaultdict(lambda:(0,0))
        for x,y in it.product(zs,repeat=2):
            key=h*(x+y)
            poly[key]=gauss_add(poly[key],gauss_mul(phases[x],phases[y]))
        lhs=sum(u*u+v*v for u,v in poly.values())
        rhs=(0,0)
        for x,y,z,w in it.product(zs,repeat=4):
            if x+y==z+w:
                term=gauss_mul(gauss_mul(phases[x],phases[y]),
                               conjugate(gauss_mul(phases[z],phases[w])))
                rhs=gauss_add(rhs,term)
        require(rhs==(lhs,0) and lhs>0,"weighted spectral fourth moment")
    for k in range(1,6):
        delta=F((5*11)**k+(7*13)**k-(5*13)**k-(7*11)**k,17)
        if k<=3:
            reject("tensor absorption degree "+str(k), delta%1==0)
        for z,b in it.product((7,11,13,17),(4,6,9,25)):
            for n in range(1,48):
                v=n+5*z
                inv=pow(z,-1,b)
                before=F((inv*n)**k,b)+F(n**k,7*z**k)
                after=F((inv*v-5)**k,b)+(F(v,z)-5)**k/7
                require((before-after)%1==0,"moving the distinguished endpoint")
    for h in (1,3):
        for z in (7,11,13):
            X=15
            departure=[v for v in range(1,(X+h)*z+1) if 1<=v-h*z<=X*z]
            require(departure==list(range(h*z+1,(X+h)*z+1)), "shifted endpoint cutoff")
    # Check the two typeset denominators independently of the JSON summary.
    require(F(1,2**36*100000*583)==F(1,4006345493708800000) and
            F(1,2**36*100000*773728)==F(1,5317018329599180800000),
            "printed powers")


def affine_and_dynamics(full):
    def local(n,d):
        total=0
        for p in set(primes_of(n)) | set(primes_of(d)):
            a,b=n,d
            i,j=0,0
            while a%p==0:
                i+=1
                a//=p
            while b%p==0:
                j+=1
                b//=p
            if i:
                if i<j:
                    return None
                total+=(p+1)*(i-j)**2
        return total%4
    for d,n in it.product((1,2,4,6,9,12,45,49,81),range(1,260 if full else 60)):
        require(local(d*n,d)==local(n,1),"affine local change")
    reject("divide by a vanishing prime value",local(2,4) is not None)
    for a,b,c,d in ((2,1,3,5),(4,-2,6,0),(5,0,3,1),(2,7,2,8)):
        h=a*d-c*b
        for n in range(2,70):
            m=c*(a*n+b)
            require(m+h==a*(c*n+d) and F(m-c*b,a*c)==n and h>0,
                    "affine substitution")
    # Check degree r in the binomial basis by iterating an affine Jordan block.
    for r in range(1,9 if full else 5):
        y=[F(i+3,i+7) for i in range(r)]
        b=[F(2*i+1,13+i) for i in range(r)]
        cur=y.copy()
        for n in range(49):
            for j in range(r):
                exact=sum(math.comb(n,i)*y[j+i]+math.comb(n,i+1)*b[j+i]
                          for i in range(r-j))
                require(exact%1==cur[j]%1,"unipotent base")
            cur=[(cur[j]+(cur[j+1] if j+1<r else 0)+b[j])%1 for j in range(r)]
    # Independent fourth roots on the coordinates give exact pair orthogonality.
    H=5 if full else 4
    probes=[(0,1,3,2,0),(1,3,3,1,2),(3,1,2,0,1)]
    weights=(F(1,3),F(2,3))
    counts=(1,2)
    accum=F(0)
    for row in it.product(range(4),repeat=H):
        for index,w in enumerate(weights):
            squares=[]
            for probe in probes[:counts[index]]:
                a=b=0
                for j in range(H):
                    dx,dy=rotate(row[j]+probe[j])
                    a+=dx
                    b+=dy
                squares.append(F(a*a+b*b,H*H))
            require(max(squares)<=sum(squares),"cover maximum")
            accum+=w*sum(squares)
    mean=accum/4**H
    require(mean==sum(w*m for w,m in zip(weights,counts))/H<=F(max(counts),H),
            "fiber diagonal")
    reject("persistent diagonal at growing length with fixed cover",mean==1)
    return {"block_length":H, "exact_second_moment":str(mean)}


def sieve(N):
    # Least prime factor recurrence for the classical functions.
    spf=list(range(N+1))
    for p in range(2,math.isqrt(N)+1):
        if spf[p]==p:
            for m in range(p*p,N+1,p):
                if spf[m]==m:
                    spf[m]=p
    mu=[0,1]+[0]*(N-1)
    lam=[0,1]+[0]*(N-1)
    Omega=[0]*(N+1)
    for n in range(2,N+1):
        p=spf[n]
        m=n//p
        mu[n]=0 if m%p==0 else -mu[m]
        lam[n]=-lam[m]
        Omega[n]=Omega[m]+1
    for n in range(1,min(500,N)+1):
        require(Omega[n]==omega_power(n) and lam[n]==(-1)**Omega[n] and
                mu[n]==(-1)**Omega[n]*int(len(primes_of(n))==Omega[n]),
                "sieve independently factored")
    return mu,lam,Omega


def numerical(full):
    sizes=(10000,50000,100000) if full else (10000,16000)
    mu,lam,omega=sieve(3*max(sizes)+19)
    chi=(0,1,-1,-1,1)
    def phase(x):
        return cmath.exp(2j*math.pi*(x%1))
    def complex_f(n):
        return chi[n%5]*lam[n]*cmath.exp(1.75j*math.log(n))
    def g(n):
        return (1j)**(omega[n]%4)*mu[n]**2
    result={}
    for X in sizes:
        totals=defaultdict(complex)
        states=[(0.125,0.37),(0.325,0.77),(0.72,0.03)]
        rotations=(math.sqrt(2)-1, F(1,7), math.sqrt(3)/X)
        for n in range(1,X+1):
            a=n*n
            rational=phase(a%5/5)
            minor=phase(math.sqrt(2)*a+(n%7)/7)
            moving=phase((5+math.sqrt(3))*n/X+(n**3%11)/11+1.6*(n/X)**3)
            v=mu[n]*g(n+5)
            f=complex_f(n)
            totals["mu_g_moving"]+=v*moving
            totals["mu_g_minor"]+=v*minor
            totals["mu_g_rational"]+=v*rational
            totals["lambda_g_linear"]+=lam[n]*g(n+1)*phase(0.31*n+12*n/X)
            totals["mu_g_affine"]+=mu[2*n+1]*g(3*n+5)*moving
            totals["strong_f_g_moving"]+=f*g(n+3)*moving
            totals["strong_self_quadratic"]+=f*complex_f(n+5).conjugate()*minor
            totals["powers"]+=cmath.exp(-8j*math.log1p(5/n))
            totals["scale_height"]+=cmath.exp(-10j*X*math.log1p(1/n))
            pair=chi[n%5]*chi[(n+5)%5]
            totals["characters"]+=pair
            totals["characters_minor"]+=pair*minor
            totals["character_zero"]+=chi[n%5]
            totals["character_revealed"]+=chi[n%5]*rational
            totals["slow_irrational"]+=phase(math.sqrt(2)*n/(X*X))
            for i,(x,y) in enumerate(states):
                y=(y+2*x+0.21*math.sin(math.tau*x)+0.09*abs(math.sin(math.pi*x)))%1
                x=(x+float(rotations[i]))%1
                states[i]=(x,y)
                obs=phase(y+3*x)
                totals["torus_f_"+str(i)]+=f*obs
                totals["torus_mu_"+str(i)]+=mu[n]*obs
        out={k:abs(z)/X for k,z in totals.items()}
        require(out["powers"]>0.95 and abs(out["characters"]-0.8)<1e-10,
                "persistent examples")
        require(out["character_zero"]<1e-10 and out["character_revealed"]>0.74,
                "rational reveal")
        require(out["scale_height"]>0.05 and out["slow_irrational"]>0.99,"height controls")
        reject("power pair cancels at "+str(X),out["powers"]<=0.2)
        reject("character pair cancels at "+str(X),out["characters"]<=0.2)
        reject("every irrational coefficient escapes at "+str(X),out["slow_irrational"]<0.2)
        controls={"powers","scale_height","characters","character_revealed","slow_irrational"}
        for key,value in out.items():
            if key not in controls:
                require(math.isfinite(value) and value<0.18,"numerical sanity",(X,key,value))
        result[str(X)]={k:round(v,8) for k,v in out.items()}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("quick","full"),default="quick")
    args=parser.parse_args()
    full=args.mode=="full"
    audit=hygiene()
    frequency_tests()
    out={"mode":args.mode, "ast":audit, "budget":budgets(full),
         "formal_phase_keys":exact_recovery(full),"crt_product":crt_checks(full),
         "walks":walk_checks(full),"rectangles":polynomial_checks(full),
         "matrices":normalized_trace(full),"fiber":affine_and_dynamics(full),
         "averages":numerical(full)}
    out.update(status="PASS",checks=dict(CHECKS),negative_controls=len(REJECTIONS),
               finite_only=True)
    print("AST "+"/".join(map(str,audit)))
    print("PASS "+args.mode)
    print(json.dumps(out,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()

