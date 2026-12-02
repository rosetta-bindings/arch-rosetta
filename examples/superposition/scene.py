# =============================================================================
#  VTK helpers shared by builder.py and viewer.py
# =============================================================================

import sys

import numpy as np
import vtkmodules.qt

import theme

# On macOS the default QWidget base paints on screen, and with recent Qt 6 /
# VTK 9 every vtkCocoaRenderWindow frame re-dirties the layer, so paintEvent ->
# Render() loops forever inside the first expose: a Dock icon, no window. The
# QOpenGLWidget base renders through Qt's own GL path instead. Must be set
# before QVTKRenderWindowInteractor is imported.
if sys.platform == "darwin":
    vtkmodules.qt.QVTKRWIBase = "QOpenGLWidget"

vtkmodules.qt.PyQtImpl = "PySide6"

import vtkmodules.vtkRenderingOpenGL2  # noqa: F401  (registers the OpenGL backend)
import vtkmodules.vtkInteractionStyle  # noqa: F401
import vtkmodules.vtkRenderingVolumeOpenGL2  # noqa: F401
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: F401
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkLookupTable, vtkPoints
from vtkmodules.vtkCommonDataModel import (vtkCellArray, vtkImageData, vtkPiecewiseFunction,
                                           vtkPolyData, vtkStructuredGrid)
from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkContourFilter, vtkTriangleFilter
from vtkmodules.vtkFiltersGeometry import vtkStructuredGridGeometryFilter
from vtkmodules.vtkFiltersModeling import vtkOutlineFilter
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor, vtkCubeAxesActor, vtkScalarBarActor
from vtkmodules.vtkRenderingCore import (vtkActor, vtkColorTransferFunction, vtkMapper, vtkPolyDataMapper,
                                         vtkRenderer, vtkVolume, vtkVolumeProperty)
from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkSmartVolumeMapper

FAULT_COLORS = [(0.85, 0.37, 0.01), (0.46, 0.44, 0.70), (0.11, 0.62, 0.47), (0.91, 0.16, 0.54),
                (0.40, 0.65, 0.12), (0.90, 0.67, 0.01), (0.65, 0.46, 0.11), (0.40, 0.40, 0.40)]

COLORMAPS = ["Cool to warm", "Rainbow", "Viridis", "Grey"]

_VIRIDIS = [(0.267, 0.005, 0.329), (0.283, 0.141, 0.458), (0.254, 0.265, 0.530), (0.207, 0.372, 0.553),
            (0.164, 0.471, 0.558), (0.128, 0.567, 0.551), (0.135, 0.659, 0.518), (0.267, 0.749, 0.441),
            (0.478, 0.821, 0.318), (0.741, 0.873, 0.150), (0.993, 0.906, 0.144)]


# -----------------------------------------------------------------------------
# datasets
# -----------------------------------------------------------------------------
def _points(P):
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(P, dtype=np.float64), deep=1))
    return pts


def triangles_polydata(V, T):
    pd = vtkPolyData()
    pd.SetPoints(_points(V))
    T = np.asarray(T, np.int64)
    offsets = np.arange(0, 3 * len(T) + 1, 3, dtype=np.int64)
    cells = vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=1), numpy_to_vtkIdTypeArray(T.ravel().copy(), deep=1))
    pd.SetPolys(cells)
    return pd


def polydata_to_mesh(pd):
    """Any vtkPolyData -> (V (n,3), T (m,3)) triangles, cleaned."""
    tf = vtkTriangleFilter()
    tf.SetInputData(pd)
    cl = vtkCleanPolyData()
    cl.SetInputConnection(tf.GetOutputPort())
    cl.Update()
    out = cl.GetOutput()
    V = vtk_to_numpy(out.GetPoints().GetData()).astype(float)
    conn = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).astype(int)
    return V, conn.reshape(-1, 3)


def read_mesh_file(path):
    """Read a triangulated surface with a VTK reader (obj, stl, ply, vtp, vtk)."""
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "obj":
        from vtkmodules.vtkIOGeometry import vtkOBJReader as R
    elif ext == "stl":
        from vtkmodules.vtkIOGeometry import vtkSTLReader as R
    elif ext == "ply":
        from vtkmodules.vtkIOPLY import vtkPLYReader as R
    elif ext == "vtp":
        from vtkmodules.vtkIOXML import vtkXMLPolyDataReader as R
    elif ext == "vtk":
        from vtkmodules.vtkIOLegacy import vtkPolyDataReader as R
    else:
        raise ValueError(f"unsupported mesh format '.{ext}'")
    r = R()
    r.SetFileName(path)
    r.Update()
    return polydata_to_mesh(r.GetOutput())


def grid_dataset(points, dims, gtype):
    """Structured grid for a plane, image data for a volume."""
    if gtype == "volume":
        nx, ny, nz = dims
        P = points
        img = vtkImageData()
        img.SetDimensions(nx, ny, nz)
        img.SetOrigin(*P[0])
        sx = (P[nx - 1, 0] - P[0, 0]) / max(nx - 1, 1)
        sy = (P[nx * (ny - 1), 1] - P[0, 1]) / max(ny - 1, 1)
        sz = (P[nx * ny * (nz - 1), 2] - P[0, 2]) / max(nz - 1, 1)
        img.SetSpacing(sx or 1.0, sy or 1.0, sz or 1.0)
        return img
    sg = vtkStructuredGrid()
    sg.SetDimensions(*dims)
    sg.SetPoints(_points(points))
    return sg


def set_scalars(ds, values, name="field", cell=False):
    arr = numpy_to_vtk(np.ascontiguousarray(values, dtype=np.float64), deep=1)
    arr.SetName(name)
    data = ds.GetCellData() if cell else ds.GetPointData()
    data.SetScalars(arr)
    ds.Modified()


# -----------------------------------------------------------------------------
# colour maps
# -----------------------------------------------------------------------------
def make_lut(name, vmin, vmax, n=256, nan=(0.6, 0.6, 0.6)):
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        vmin, vmax = 0.0, 1.0
    if vmax <= vmin:
        vmax = vmin + max(abs(vmin) * 1e-6, 1e-12)
    ctf = color_function(name, vmin, vmax)
    lut = vtkLookupTable()
    lut.SetNumberOfTableValues(max(int(n), 2))
    lut.SetRange(vmin, vmax)
    for i in range(lut.GetNumberOfTableValues()):
        v = vmin + (vmax - vmin) * (i + 0.5) / lut.GetNumberOfTableValues()
        lut.SetTableValue(i, *ctf.GetColor(v), 1.0)
    lut.SetNanColor(*nan, 1.0)
    lut.UseBelowRangeColorOn()
    lut.UseAboveRangeColorOn()
    lut.SetBelowRangeColor(*ctf.GetColor(vmin), 1.0)
    lut.SetAboveRangeColor(*ctf.GetColor(vmax), 1.0)
    lut.Build()
    return lut


def color_function(name, vmin, vmax):
    ctf = vtkColorTransferFunction()
    if name == "Cool to warm":
        ctf.SetColorSpaceToDiverging()
        ctf.AddRGBPoint(vmin, 0.231, 0.299, 0.754)
        ctf.AddRGBPoint(vmax, 0.706, 0.016, 0.150)
    elif name == "Rainbow":
        ctf.SetColorSpaceToHSV()
        ctf.HSVWrapOff()
        ctf.AddHSVPoint(vmin, 0.667, 1.0, 1.0)
        ctf.AddHSVPoint(vmax, 0.0, 1.0, 1.0)
    elif name == "Viridis":
        for i, c in enumerate(_VIRIDIS):
            ctf.AddRGBPoint(vmin + (vmax - vmin) * i / (len(_VIRIDIS) - 1), *c)
    else:
        ctf.AddRGBPoint(vmin, 0.05, 0.05, 0.05)
        ctf.AddRGBPoint(vmax, 0.95, 0.95, 0.95)
    return ctf


def scalar_bar(title, lut, x, y=0.05):
    sb = vtkScalarBarActor()
    sb.SetLookupTable(lut)
    sb.SetTitle(title)
    sb.SetNumberOfLabels(5)
    sb.SetLabelFormat("%-#6.3g")
    sb.SetPosition(x, y)
    sb.SetWidth(0.07)
    sb.SetHeight(0.42)
    sb.UnconstrainedFontSizeOn()
    for prop in (sb.GetTitleTextProperty(), sb.GetLabelTextProperty()):
        prop.SetFontSize(12)
        prop.SetColor(*theme.VTK_TEXT)
        prop.ShadowOff()
        prop.ItalicOff()
    sb.GetTitleTextProperty().BoldOn()
    return sb


def robust_range(values, clip=2.0):
    """Percentile range: points next to a fault are singular and would crush
    the colour scale otherwise."""
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    if clip <= 0:
        return float(v.min()), float(v.max())
    return float(np.percentile(v, clip)), float(np.percentile(v, 100 - clip))


# -----------------------------------------------------------------------------
# scene furniture
# -----------------------------------------------------------------------------
def new_renderer():
    ren = vtkRenderer()
    ren.SetBackground(*theme.VTK_BG)
    return ren


def oblique_camera(ren):
    """South-East, from above: the usual geological 3D view (z up)."""
    ren.ResetCamera()
    cam = ren.GetActiveCamera()
    cam.SetViewUp(0, 0, 1)
    fp = np.array(cam.GetFocalPoint())
    cam.SetPosition(*(fp + cam.GetDistance() * np.array([0.55, -0.65, 0.52])))
    ren.ResetCamera()


def trackball_interaction(interactor):
    """Camera moves only while a mouse button is down AND the mouse is dragged
    (the default joystick mode keeps rotating as long as the button is held)."""
    style = vtkInteractorStyleTrackballCamera()
    interactor.SetInteractorStyle(style)
    return style


def orientation_widget(interactor):
    axes = vtkAxesActor()
    axes.SetXAxisLabelText("E")
    axes.SetYAxisLabelText("N")
    axes.SetZAxisLabelText("Up")
    w = vtkOrientationMarkerWidget()
    w.SetOrientationMarker(axes)
    w.SetInteractor(interactor)
    w.SetViewport(0.0, 0.0, 0.16, 0.16)
    w.EnabledOn()
    w.InteractiveOff()
    return w


def cube_axes(ren, bounds):
    ca = vtkCubeAxesActor()
    ca.SetBounds(bounds)
    ca.SetCamera(ren.GetActiveCamera())
    ca.SetXTitle("x (m)")
    ca.SetYTitle("y (m)")
    ca.SetZTitle("z (m)")
    ca.SetFlyModeToOuterEdges()
    for i in range(3):
        ca.GetTitleTextProperty(i).SetColor(*theme.VTK_TEXT)
        ca.GetLabelTextProperty(i).SetColor(*theme.VTK_TEXT)
    ca.GetXAxesLinesProperty().SetColor(*theme.VTK_LINES)
    ca.GetYAxesLinesProperty().SetColor(*theme.VTK_LINES)
    ca.GetZAxesLinesProperty().SetColor(*theme.VTK_LINES)
    return ca


def actor_for(source_or_data, color=None, opacity=1.0, edges=False, lut=None, cell=False):
    m = vtkPolyDataMapper()
    if hasattr(source_or_data, "GetOutputPort"):
        m.SetInputConnection(source_or_data.GetOutputPort())
    else:
        m.SetInputData(source_or_data)
    if lut is None:
        m.ScalarVisibilityOff()
    else:
        m.SetLookupTable(lut)
        m.UseLookupTableScalarRangeOn()
        m.SetScalarModeToUseCellData() if cell else m.SetScalarModeToUsePointData()
    a = vtkActor()
    a.SetMapper(m)
    p = a.GetProperty()
    if color is not None:
        p.SetColor(*color)
    p.SetOpacity(opacity)
    if edges:
        p.EdgeVisibilityOn()
        p.SetEdgeColor(0.25, 0.25, 0.25)
        p.SetLineWidth(0.5)
    return a


def surface_filter(ds):
    """Structured grid -> polydata (for mapping/contouring)."""
    f = vtkStructuredGridGeometryFilter()
    f.SetInputData(ds)
    return f


def outline(ds):
    f = vtkOutlineFilter()
    f.SetInputData(ds)
    return f


def lines_over_surface(surface_actor, lines_actor):
    """Draw contour lines lying ON a surface without z-fighting (flicker): the
    surface polygons are pushed slightly back in depth and the lines pulled
    forward (OpenGL polygon offset, per mapper; the geometry is unchanged, so it
    works from both sides of a two-sided fault)."""
    vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
    surface_actor.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(1.5, 2.0)
    lines_actor.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(-1.5, -4.0)


def contour(input_port_or_data, values):
    c = vtkContourFilter()
    if hasattr(input_port_or_data, "GetOutputPort"):
        c.SetInputConnection(input_port_or_data.GetOutputPort())
    else:
        c.SetInputData(input_port_or_data)
    set_contour_values(c, values)
    return c


def set_contour_values(c, values):
    c.SetNumberOfContours(len(values))
    for i, v in enumerate(values):
        c.SetValue(i, float(v))
    c.Modified()


def volume_for(img, lut, opacity_mode="V-shape", max_opacity=0.25):
    m = vtkSmartVolumeMapper()
    m.SetInputData(img)
    prop = vtkVolumeProperty()
    prop.ShadeOff()
    prop.SetInterpolationTypeToLinear()
    vol = vtkVolume()
    vol.SetMapper(m)
    vol.SetProperty(prop)
    update_volume_transfer(vol, lut, opacity_mode, max_opacity)
    return vol


def update_volume_transfer(vol, lut, opacity_mode, max_opacity):
    vmin, vmax = lut.GetRange()
    ctf = vtkColorTransferFunction()
    n = lut.GetNumberOfTableValues()
    for i in range(n):
        v = vmin + (vmax - vmin) * (i + 0.5) / n
        ctf.AddRGBPoint(v, *lut.GetTableValue(i)[:3])
    otf = vtkPiecewiseFunction()
    mid = 0.5 * (vmin + vmax)
    if opacity_mode == "Ramp up":
        otf.AddPoint(vmin, 0.0)
        otf.AddPoint(vmax, max_opacity)
    elif opacity_mode == "Ramp down":
        otf.AddPoint(vmin, max_opacity)
        otf.AddPoint(vmax, 0.0)
    elif opacity_mode == "Uniform":
        otf.AddPoint(vmin, max_opacity)
        otf.AddPoint(vmax, max_opacity)
    else:  # V-shape: highlight both extremes
        otf.AddPoint(vmin, max_opacity)
        otf.AddPoint(mid, 0.0)
        otf.AddPoint(vmax, max_opacity)
    p = vol.GetProperty()
    p.SetColor(ctf)
    p.SetScalarOpacity(otf)
    p.SetScalarOpacityUnitDistance(_unit_distance(vol))


def _unit_distance(vol):
    b = vol.GetMapper().GetInput().GetBounds()
    diag = np.sqrt((b[1] - b[0]) ** 2 + (b[3] - b[2]) ** 2 + (b[5] - b[4]) ** 2)
    return max(diag / 60.0, 1e-6)
