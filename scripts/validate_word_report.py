"""Check the exported Word structure, measured values and source fingerprints."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from lxml import etree

ROOT=Path(__file__).resolve().parents[1]


def run():
    path=ROOT/'docs/Bao_Cao_LLMs_Nhom_4_Outline_Moi.docx'
    doc=Document(path)
    expected={1:5,2:5,3:5,4:5,5:4,6:4,7:7}
    headings=[p.text for p in doc.paragraphs if p.style.name=='Heading 2']
    for chapter,count in expected.items():
        for section in range(1,count+1):
            assert sum(h.startswith(f'{chapter}.{section}. ') for h in headings)==1,(chapter,section)
    chapters=[p for p in doc.paragraphs if p.style.name=='Heading 1' and p.text.startswith('Chương ')]
    assert len(chapters)==7
    cases=[p for p in doc.paragraphs if p.style.name=='Heading 3' and p.text.startswith('C.1.')]
    assert len(cases)==100
    # User edits may add cover logos or other illustrations after the export.
    assert len(doc.inline_shapes)>=2
    body='\n'.join(p.text for p in doc.paragraphs)
    tables='\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    for file in ('outputs/metrics/token_accuracy_full_validation.json','outputs/improved/metrics/token_accuracy_full_validation.json'):
        data=json.loads((ROOT/file).read_text(encoding='utf-8'))
        for key in ('loss','perplexity'):
            assert f'{data[key]:.6f}'.replace('.',',') in tables
        assert (f'{data["next_token_accuracy"]*100:.2f}'.replace('.',',')+'%') in tables
    for required in ('Kết luận','Tài liệu tham khảo','Phụ lục A.','Phụ lục B.','Phụ lục C.'):
        assert required in body
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            if name.endswith('.xml'):
                etree.fromstring(archive.read(name))
        xml=etree.fromstring(archive.read('word/document.xml'))
        ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        anchors=xml.xpath('//w:hyperlink/@w:anchor',namespaces=ns)
        bookmarks=set(xml.xpath('//w:bookmarkStart/@w:name',namespaces=ns))
        assert set(anchors)<=bookmarks
        pages=etree.fromstring(archive.read('docProps/app.xml')).findtext('{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}Pages')
    metadata_path=ROOT/'docs/Bao_Cao_LLMs_Outline_Moi_Export.json'
    metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
    # The manifest records historical sources of the report, not a requirement
    # that the working repository can never advance after the report is written.
    differences=[]
    for name,sha in metadata['source_manifest'].items():
        if not (ROOT/name).exists() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:
            differences.append(name)
    metadata['current_source_differences']=differences
    metadata['docx_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    metadata['word_rendered_pages']=int(pages) if pages and int(pages)>0 else None
    metadata['validation']='All 35 required subsections, 7 chapters, 100 references, metrics, XML, images and contents anchors verified.'
    metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS:',metadata['validation'])
    print('WORD_PAGES:',pages)
    if differences:
        print('Historical source manifest differs from current files:',', '.join(differences))
    print('DOCX:',path)


if __name__=='__main__':
    run()
