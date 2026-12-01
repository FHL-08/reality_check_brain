"""Print at actual size on A4. Outside dashed lines are trim guides, not tag borders."""

import cv2
import numpy as np


def svg():
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    items=['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
           '<rect width="210" height="297" fill="white"/>']
    for i,face in enumerate(("+X","+Y","-X","-Y","+Z")):
        x,y=15+96*(i%2),6+94*(i//2)
        bits=cv2.aruco.generateImageMarker(dictionary,i,6)
        items.append(f'<rect x="{x}" y="{y}" width="84" height="84" fill="none" stroke="#777" stroke-width=".1" stroke-dasharray="1 1"/>')
        for r,c in np.argwhere(bits==0):
            items.append(f'<rect x="{x+12+10*c}" y="{y+12+10*r}" width="10" height="10"/>')
        items.append(f'<text x="{x}" y="{y+88}" font-size="3">ID {i} / {face} / printed bottom faces {"-Y" if i==4 else "-Z"}</text>')
    items.append('<path d="M111 244h80m-80 -2v4m80 -4v4" stroke="black" fill="none" stroke-width=".25"/>')
    items.append('<text x="111" y="251" font-size="3">Check 80 mm. Print at 100%, no fit to page.</text></svg>')
    return "\n".join(items)


if __name__=="__main__":
    print(svg())
