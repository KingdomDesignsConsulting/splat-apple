"""Check the native optimizer's actual update against independent central differences."""
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import reference as ref


def paint(data):
    y, x = np.mgrid[:36, :64]
    canvas = np.zeros((36, 64, 3))
    for row in data[::-1]:
        mu, _, _, covariance = ref.project(row)
        d = np.stack([x-mu[0], y-mu[1]], axis=2)
        q = np.einsum("...i,ij,...j->...", d, np.linalg.inv(covariance), d)
        alpha = row[7] * np.exp(-.5*q)
        alpha[(alpha < 1/255) | (q > 3.33**2)] = 0
        canvas += alpha[:, :, None]*(row[4:7]-canvas)
    return canvas


def test(binary, n):
    data = ref.fixture()[:n].astype(float)
    pose = np.array([*np.eye(3).ravel(), 0,0,0,*ref.LENS], "<f4")
    target = (paint(data) + np.array([.025, -.014, .018])).clip(0,1).astype("<f4")
    packet = (np.array([n,64,36,1,1], "<i4").tobytes() + data.astype("<f4").tobytes() +
              pose.tobytes() + target.tobytes())
    result = np.frombuffer(subprocess.check_output([str(binary)], input=packet), "<f4").reshape(n,16)
    original = paint(data)
    predicted = data.copy()
    for i in range(n):
        grad = []
        for field in range(4, 9):
            def shifted(step):
                fork = data.copy()
                if field == 8:
                    fork[i, 8:] *= np.exp(2*step)
                elif field == 7:
                    fork[i, 7] *= np.exp(step)
                else:
                    fork[i, field] += step
                return paint(fork)
            eps = 1e-6
            derivative = (shifted(eps) - shifted(-eps))/(2*eps)
            grad.append(float((derivative*(original-target)).sum()))
            if field == 4:
                weight = derivative[:, :, 0].sum()
            if field == 7:
                curvature = (derivative**2).sum()
        damp = .012+.07*weight+curvature
        predicted[i, 4:7] = np.clip(data[i, 4:7]-.55*np.array(grad[:3])/(weight+.03), 0, 1)
        predicted[i, 7] *= np.exp(-grad[3]/damp)
        predicted[i, 8:] *= np.exp(-.30*grad[4]/damp)
    error = np.abs(result-predicted)
    print("layers",n,"max error",float(error.max()))
    np.testing.assert_allclose(result,predicted,rtol=1e-5,atol=2e-6)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp)/"learn"
        subprocess.run(["/usr/bin/clang++","-std=c++17","-O3",str(Path(__file__).with_name("learn.cpp")),
                        "-o",str(binary)], check=True, timeout=60)
        test(binary,1)
        test(binary,2)
