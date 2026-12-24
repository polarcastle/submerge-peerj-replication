#!/usr/bin/env python
"""Build and normalize the PD manuscript DOCX from its Markdown source."""
import argparse
import copy
import subprocess
import zipfile
from pathlib import Path

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS = {"w": W, "ct": CT, "m": M}
TABLE_WIDTHS = [
    [1500, 1600, 1700, 1600, 2959],
    [2300, 1800, 2600, 2659],
    [1500, 1500, 2500, 1800, 2059],
    [2600, 2253, 2253, 2253],
    [1550, 900, 1000, 1000, 1000, 3859],
    [1700, 1000, 1300, 1300, 1700, 2159],
    [1700, 1500, 1400, 1500, 1400, 1659],
    [1650, 2000, 1900, 1900, 1909],
]


def _child(parent, name, namespace=W):
    element = parent.find(f"{{{namespace}}}{name}")
    if element is None:
        element = etree.Element(f"{{{namespace}}}{name}")
        parent.insert(0, element)
    return element


def _paragraph_flag(paragraph, name: str) -> None:
    properties = paragraph.find(f"{{{W}}}pPr")
    if properties is None:
        properties = etree.Element(f"{{{W}}}pPr")
        paragraph.insert(0, properties)
    if properties.find(f"{{{W}}}{name}") is not None:
        return
    order = {"pStyle": 0, "keepNext": 1, "keepLines": 2, "numPr": 3}
    position = 0
    for child in properties:
        local = etree.QName(child).localname
        if order.get(local, 100) < order[name]:
            position += 1
    properties.insert(position, etree.Element(f"{{{W}}}{name}"))


def normalize_document(xml_bytes: bytes) -> bytes:
    root = etree.fromstring(xml_bytes)
    tables = root.xpath("//w:tbl", namespaces=NS)
    if len(tables) != len(TABLE_WIDTHS):
        raise ValueError(f"expected {len(TABLE_WIDTHS)} tables, found {len(tables)}")
    for table, widths in zip(tables, TABLE_WIDTHS):
        properties = table.find(f"{{{W}}}tblPr")
        if properties is None:
            properties = etree.Element(f"{{{W}}}tblPr")
            table.insert(0, properties)
        table_width = _child(properties, "tblW")
        table_width.set(f"{{{W}}}w", str(sum(widths)))
        table_width.set(f"{{{W}}}type", "dxa")
        layout = properties.find(f"{{{W}}}tblLayout")
        if layout is None:
            layout = etree.Element(f"{{{W}}}tblLayout")
            look = properties.find(f"{{{W}}}tblLook")
            properties.insert(list(properties).index(look) if look is not None else len(properties), layout)
        layout.set(f"{{{W}}}type", "fixed")
        grid = table.find(f"{{{W}}}tblGrid")
        if grid is None:
            grid = etree.Element(f"{{{W}}}tblGrid")
            table.insert(1, grid)
        for column in list(grid):
            grid.remove(column)
        for width in widths:
            column = etree.SubElement(grid, f"{{{W}}}gridCol")
            column.set(f"{{{W}}}w", str(width))
        rows = table.findall(f"{{{W}}}tr")
        for row_index, row in enumerate(rows):
            row_properties = row.find(f"{{{W}}}trPr")
            if row_properties is None:
                row_properties = etree.Element(f"{{{W}}}trPr")
                row.insert(0, row_properties)
            if row_properties.find(f"{{{W}}}cantSplit") is None:
                row_properties.append(etree.Element(f"{{{W}}}cantSplit"))
            if row_index < len(rows) - 1:
                for paragraph in row.xpath(".//w:p", namespaces=NS):
                    paragraph_properties = paragraph.find(f"{{{W}}}pPr")
                    if paragraph_properties is None:
                        paragraph_properties = etree.Element(f"{{{W}}}pPr")
                        paragraph.insert(0, paragraph_properties)
                    if paragraph_properties.find(f"{{{W}}}keepNext") is None:
                        keep = etree.Element(f"{{{W}}}keepNext")
                        style = paragraph_properties.find(f"{{{W}}}pStyle")
                        paragraph_properties.insert(1 if style is not None else 0, keep)
            cells = row.findall(f"{{{W}}}tc")
            if len(cells) != len(widths):
                raise ValueError("unexpected table cell count")
            for cell, width in zip(cells, widths):
                cell_properties = cell.find(f"{{{W}}}tcPr")
                if cell_properties is None:
                    cell_properties = etree.Element(f"{{{W}}}tcPr")
                    cell.insert(0, cell_properties)
                cell_width = cell_properties.find(f"{{{W}}}tcW")
                if cell_width is None:
                    cell_width = etree.Element(f"{{{W}}}tcW")
                    cell_properties.insert(0, cell_width)
                cell_width.set(f"{{{W}}}w", str(width))
                cell_width.set(f"{{{W}}}type", "dxa")
    for paragraph in root.xpath("//w:p[w:drawing]", namespaces=NS):
        _paragraph_flag(paragraph, "keepNext")
    for paragraph in root.xpath("//w:p", namespaces=NS):
        text = "".join(paragraph.itertext()).strip()
        if text.startswith(("Figure ", "Table ")):
            _paragraph_flag(paragraph, "keepLines")
    for properties in root.xpath("//w:pPr[w:pStyle and w:numPr]", namespaces=NS):
        style = properties.find(f"{{{W}}}pStyle")
        if list(properties).index(style) > list(properties).index(properties.find(f"{{{W}}}numPr")):
            properties.remove(style)
            properties.insert(0, style)
    for properties in root.xpath("//m:rPr[m:sty and m:scr]", namespaces=NS):
        style = properties.find(f"{{{M}}}sty")
        script = properties.find(f"{{{M}}}scr")
        if list(properties).index(script) > list(properties).index(style):
            properties.remove(script)
            properties.insert(list(properties).index(style), script)
    for properties in root.xpath("//m:rPr[m:sty and m:nor]", namespaces=NS):
        properties.remove(properties.find(f"{{{M}}}sty"))
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def normalize_content_types(xml_bytes: bytes) -> bytes:
    root = etree.fromstring(xml_bytes)
    png = root.xpath("./ct:Default[translate(@Extension, 'PNG', 'png')='png']", namespaces=NS)
    if not png:
        element = etree.Element(f"{{{CT}}}Default")
        element.set("Extension", "png")
        element.set("ContentType", "image/png")
        root.insert(0, element)
    else:
        for element in png:
            element.set("Extension", "png")
            element.set("ContentType", "image/png")
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def build(source: Path, reference: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"refuse to overwrite manuscript: {output}")
    subprocess.run([
        "pandoc", str(source), "--reference-doc", str(reference),
        "--resource-path", str(source.parent), "-o", str(output),
    ], check=True)
    with zipfile.ZipFile(output) as archive:
        entries = {info.filename: (copy.copy(info), archive.read(info.filename))
                   for info in archive.infolist()}
    entries["word/document.xml"] = (
        entries["word/document.xml"][0],
        normalize_document(entries["word/document.xml"][1]),
    )
    entries["[Content_Types].xml"] = (
        entries["[Content_Types].xml"][0],
        normalize_content_types(entries["[Content_Types].xml"][1]),
    )
    relationships = etree.fromstring(entries["word/_rels/document.xml.rels"][1])
    referenced_media = {"word/" + relationship.get("Target")
                        for relationship in relationships
                        if relationship.get("Type", "").endswith("/image")}
    for name in list(entries):
        if name.startswith("word/media/") and name not in referenced_media:
            del entries[name]
    with zipfile.ZipFile(reference) as archive:
        entries["word/settings.xml"] = (entries["word/settings.xml"][0],
                                        archive.read("word/settings.xml"))
    temporary = output.with_suffix(".normalized.docx")
    with zipfile.ZipFile(temporary, "w") as archive:
        for name, (info, payload) in entries.items():
            archive.writestr(info, payload)
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    build(Path(args.source), Path(args.reference), Path(args.output))


if __name__ == "__main__":
    main()
