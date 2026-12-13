import xml.etree.ElementTree as ET

def dpr_filter(xml):
    """Scale spatial user units only; kernels, orders and thresholds stay frozen.

    As in CatsDogs, native expressions resolve in a browser template literal.
    Convolution samples remain the rasterizer's native device pixels (the same
    default kernelUnitLength used by the original graph and CatsDogs).
    """
    root = ET.fromstring(xml)
    for node in root.iter():
        for key in ('x', 'y', 'width', 'height', 'dx', 'dy', 'radius', 'stdDeviation'):
            if key in node.attrib and '%' not in node.attrib[key]:
                values = node.attrib[key].split()
                for value in values:
                    float(value)  # reject unexpected syntax rather than guessing
                node.set(key, ' '.join('${' + v + '/dpr}' for v in values))
    return ET.tostring(root, encoding='unicode')
