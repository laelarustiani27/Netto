from django import template

register = template.Library()


@register.filter(name='replace_us')
def replace_us(value):
    """Ganti underscore (_) dengan spasi. Contoh: 'Years_of_Experience' -> 'Years of Experience'"""
    if value is None:
        return value
    return str(value).replace('_', ' ')


@register.filter(name='split')
def split(value, arg):
    """Split string by delimiter: value|split:','"""
    if value is None:
        return []
    return str(value).split(arg)


@register.filter(name='rupiah')
def rupiah(value):
    """Format angka ke format Rupiah: 20000000 -> Rp 20.000.000"""
    try:
        val = float(value)
        return f"Rp {int(round(val)):,}".replace(',', '.')
    except (ValueError, TypeError):
        return value